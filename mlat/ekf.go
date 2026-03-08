package mlat

import (
	"math"
	"sync"
	"time"
)

// Chi-squared threshold for innovation gating: 3 DOF at 95% confidence = 7.815
const chiSquared3DOF95 = 7.815

// trackPruneTimeout is how long a track can go without updates before being pruned.
const trackPruneTimeout = 60 * time.Second

// Process noise spectral density (m^2/s^3) — tuned for typical aircraft dynamics.
// Represents acceleration uncertainty per axis.
const processNoisePSD = 0.5

// Measurement noise variance (m^2) per axis.
// Reflects MLAT position fix accuracy (~50m 1-sigma).
const measurementNoiseVar = 2500.0 // 50m^2 per axis

// SmoothedPosition extends Position with EKF-derived kinematic quantities.
type SmoothedPosition struct {
	Position

	GroundSpeedKts  float64
	HeadingDeg      float64
	VerticalRateFpm float64
	TrackAge        time.Duration
}

// Track holds the EKF state for a single aircraft.
type Track struct {
	ICAO string

	// State vector: [x, y, z, vx, vy, vz] in ECEF meters and m/s.
	State [6]float64

	// Covariance matrix 6x6.
	Covariance [6][6]float64

	LastUpdate  time.Time
	UpdateCount int
}

// newTrack initialises a Track from a first position fix.
// The initial covariance is set large to reflect uncertainty before measurements.
func newTrack(icao string, pos *Position, t time.Time) *Track {
	x, y, z := LatLonAltToECEF(pos.Latitude, pos.Longitude, pos.Altitude)

	var state [6]float64
	state[0] = x
	state[1] = y
	state[2] = z
	// velocities start at zero; covariance will be large in velocity dimensions

	// Initial position uncertainty: 200m 1-sigma
	const initPosSigma = 200.0
	// Initial velocity uncertainty: 100 m/s 1-sigma (very uncertain at start)
	const initVelSigma = 100.0

	var cov [6][6]float64
	cov[0][0] = initPosSigma * initPosSigma
	cov[1][1] = initPosSigma * initPosSigma
	cov[2][2] = initPosSigma * initPosSigma
	cov[3][3] = initVelSigma * initVelSigma
	cov[4][4] = initVelSigma * initVelSigma
	cov[5][5] = initVelSigma * initVelSigma

	return &Track{
		ICAO:        icao,
		State:       state,
		Covariance:  cov,
		LastUpdate:  t,
		UpdateCount: 1,
	}
}

// Predict advances the EKF state forward by dt seconds using a constant-velocity model.
// State transition: x(k+1) = F*x(k), P(k+1) = F*P*F' + Q
func (tr *Track) Predict(dt float64) {
	if dt <= 0 {
		return
	}

	// State transition matrix F (6x6):
	//  [1 0 0 dt 0  0 ]
	//  [0 1 0 0  dt 0 ]
	//  [0 0 1 0  0  dt]
	//  [0 0 0 1  0  0 ]
	//  [0 0 0 0  1  0 ]
	//  [0 0 0 0  0  1 ]
	//
	// Propagate state.
	tr.State[0] += dt * tr.State[3]
	tr.State[1] += dt * tr.State[4]
	tr.State[2] += dt * tr.State[5]
	// velocities unchanged under constant-velocity model

	// Propagate covariance: P = F*P*F' + Q
	// Rather than materialising F explicitly, apply in-place:
	//   1. Compute FP = F * P
	//   2. Compute FPF' = FP * F'
	//   3. Add process noise Q
	p := tr.Covariance

	// FP rows:
	// For position rows (0..2): FP[i][j] = P[i][j] + dt*P[i+3][j]
	// For velocity rows (3..5): FP[i][j] = P[i][j]
	var fp [6][6]float64
	for j := 0; j < 6; j++ {
		fp[0][j] = p[0][j] + dt*p[3][j]
		fp[1][j] = p[1][j] + dt*p[4][j]
		fp[2][j] = p[2][j] + dt*p[5][j]
		fp[3][j] = p[3][j]
		fp[4][j] = p[4][j]
		fp[5][j] = p[5][j]
	}

	// FPF' cols:
	// For position columns (0..2): result[i][j] = FP[i][j] + dt*FP[i][j+3]
	// For velocity columns (3..5): result[i][j] = FP[i][j]
	var fpft [6][6]float64
	for i := 0; i < 6; i++ {
		fpft[i][0] = fp[i][0] + dt*fp[i][3]
		fpft[i][1] = fp[i][1] + dt*fp[i][4]
		fpft[i][2] = fp[i][2] + dt*fp[i][5]
		fpft[i][3] = fp[i][3]
		fpft[i][4] = fp[i][4]
		fpft[i][5] = fp[i][5]
	}

	// Process noise Q (continuous white noise acceleration model):
	//   Q_pos = PSD * dt^3/3,  Q_posvel = PSD * dt^2/2,  Q_vel = PSD * dt
	// Applied per axis independently.
	q3 := processNoisePSD * dt * dt * dt / 3.0
	q2 := processNoisePSD * dt * dt / 2.0
	q1 := processNoisePSD * dt

	for axis := 0; axis < 3; axis++ {
		fpft[axis][axis] += q3
		fpft[axis][axis+3] += q2
		fpft[axis+3][axis] += q2
		fpft[axis+3][axis+3] += q1
	}

	tr.Covariance = fpft
}

// adaptiveMeasurementNoise computes per-axis measurement noise variance from GDOP and residual.
// R = clip(residual * gdop, 50, 2000)^2
func adaptiveMeasurementNoise(gdop, residual float64) float64 {
	v := residual * gdop
	if v < 50.0 {
		v = 50.0
	}
	if v > 2000.0 {
		v = 2000.0
	}
	return v * v
}

// Update performs the EKF measurement update using a new MLAT position fix.
// The measurement model is H = [I3 | 0] (we observe x,y,z directly).
// gdop and residual are used to compute adaptive measurement noise.
// Returns true if the update was accepted (passed innovation gating).
func (tr *Track) Update(pos *Position, t time.Time, gdop, residual float64) bool {
	mx, my, mz := LatLonAltToECEF(pos.Latitude, pos.Longitude, pos.Altitude)

	// Adaptive measurement noise: weight good fixes (low GDOP, low residual) more.
	noiseVar := adaptiveMeasurementNoise(gdop, residual)

	// Innovation (measurement residual):  y = z - H*x
	innov := [3]float64{
		mx - tr.State[0],
		my - tr.State[1],
		mz - tr.State[2],
	}

	// Innovation covariance S = H*P*H' + R
	// With H = [I3|0], S = P[0:3,0:3] + R
	p := tr.Covariance
	var S [3][3]float64
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			S[i][j] = p[i][j]
		}
		S[i][i] += noiseVar
	}

	// Innovation gating: Mahalanobis distance = y' * S^-1 * y
	Sinv, err := invert3x3Arr(S)
	if err != nil {
		// Singular S; skip update but don't crash.
		return false
	}

	var mahal float64
	for i := 0; i < 3; i++ {
		var row float64
		for j := 0; j < 3; j++ {
			row += Sinv[i][j] * innov[j]
		}
		mahal += innov[i] * row
	}

	if mahal > chiSquared3DOF95 {
		// Measurement too far from predicted state; reject.
		return false
	}

	// Kalman gain K = P * H' * S^-1
	// With H = [I3|0], P*H' is the first 3 columns of P (6x3), i.e. P[:,0:3].
	// K is 6x3.
	var K [6][3]float64
	for i := 0; i < 6; i++ {
		for j := 0; j < 3; j++ {
			for k := 0; k < 3; k++ {
				K[i][j] += p[i][k] * Sinv[k][j]
			}
		}
	}

	// State update: x = x + K * y
	for i := 0; i < 6; i++ {
		for j := 0; j < 3; j++ {
			tr.State[i] += K[i][j] * innov[j]
		}
	}

	// Covariance update (Joseph form for numerical stability):
	// P = (I - K*H) * P * (I - K*H)' + K*R*K'
	//
	// Compute A = I - K*H (6x6), where H = [I3|0]
	var A [6][6]float64
	for i := 0; i < 6; i++ {
		A[i][i] = 1.0
	}
	for i := 0; i < 6; i++ {
		for j := 0; j < 3; j++ {
			A[i][j] -= K[i][j]
		}
	}

	// AP = A * P (6x6)
	var AP [6][6]float64
	for i := 0; i < 6; i++ {
		for j := 0; j < 6; j++ {
			for k := 0; k < 6; k++ {
				AP[i][j] += A[i][k] * p[k][j]
			}
		}
	}

	// APAt = AP * A' (6x6)
	var APAt [6][6]float64
	for i := 0; i < 6; i++ {
		for j := 0; j < 6; j++ {
			for k := 0; k < 6; k++ {
				APAt[i][j] += AP[i][k] * A[j][k]
			}
		}
	}

	// KRKt: K * R * K'  where R = noiseVar * I3
	// = noiseVar * K * K'
	var KRKt [6][6]float64
	for i := 0; i < 6; i++ {
		for j := 0; j < 6; j++ {
			for k := 0; k < 3; k++ {
				KRKt[i][j] += noiseVar * K[i][k] * K[j][k]
			}
		}
	}

	// Final updated covariance, enforcing symmetry.
	for i := 0; i < 6; i++ {
		for j := 0; j < 6; j++ {
			val := APAt[i][j] + KRKt[i][j]
			tr.Covariance[i][j] = val
		}
	}
	// Symmetrise to suppress floating-point drift.
	for i := 0; i < 6; i++ {
		for j := i + 1; j < 6; j++ {
			avg := (tr.Covariance[i][j] + tr.Covariance[j][i]) * 0.5
			tr.Covariance[i][j] = avg
			tr.Covariance[j][i] = avg
		}
	}

	tr.LastUpdate = t
	tr.UpdateCount++
	return true
}

// GetSmoothedPosition converts the current EKF state back to geodetic coordinates
// and computes derived kinematic quantities.
func (tr *Track) GetSmoothedPosition(now time.Time) *SmoothedPosition {
	x := tr.State[0]
	y := tr.State[1]
	z := tr.State[2]
	vx := tr.State[3]
	vy := tr.State[4]
	vz := tr.State[5]

	lat, lon, alt := ECEFToLatLonAlt(x, y, z)

	// Ground speed and heading are computed in the local ENU frame.
	// ENU unit vectors at the current position:
	latRad := lat * math.Pi / 180.0
	lonRad := lon * math.Pi / 180.0
	sinLat := math.Sin(latRad)
	cosLat := math.Cos(latRad)
	sinLon := math.Sin(lonRad)
	cosLon := math.Cos(lonRad)

	// East unit vector:  [-sinLon, cosLon, 0]
	// North unit vector: [-sinLat*cosLon, -sinLat*sinLon, cosLat]
	// Up unit vector:    [cosLat*cosLon,   cosLat*sinLon, sinLat]
	vEast := -sinLon*vx + cosLon*vy
	vNorth := -sinLat*cosLon*vx - sinLat*sinLon*vy + cosLat*vz
	vUp := cosLat*cosLon*vx + cosLat*sinLon*vy + sinLat*vz

	groundSpeedMS := math.Sqrt(vEast*vEast + vNorth*vNorth)
	groundSpeedKts := groundSpeedMS * 1.94384 // m/s to knots

	headingDeg := math.Atan2(vEast, vNorth) * 180.0 / math.Pi
	if headingDeg < 0 {
		headingDeg += 360.0
	}

	// Vertical rate in feet per minute.
	verticalRateFpm := vUp * 196.85 // m/s to ft/min

	return &SmoothedPosition{
		Position: Position{
			Latitude:  lat,
			Longitude: lon,
			Altitude:  alt,
		},
		GroundSpeedKts:  groundSpeedKts,
		HeadingDeg:      headingDeg,
		VerticalRateFpm: verticalRateFpm,
		TrackAge:        now.Sub(tr.LastUpdate),
	}
}

// invert3x3Arr inverts a [3][3]float64 matrix using Cramer's rule.
func invert3x3Arr(m [3][3]float64) ([3][3]float64, error) {
	det := m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1]) -
		m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0]) +
		m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0])

	var zero [3][3]float64
	if math.Abs(det) < 1e-30 {
		return zero, &ekfError{"singular innovation covariance"}
	}

	inv := det
	_ = inv
	invDet := 1.0 / det

	var out [3][3]float64
	out[0][0] = (m[1][1]*m[2][2] - m[1][2]*m[2][1]) * invDet
	out[0][1] = (m[0][2]*m[2][1] - m[0][1]*m[2][2]) * invDet
	out[0][2] = (m[0][1]*m[1][2] - m[0][2]*m[1][1]) * invDet
	out[1][0] = (m[1][2]*m[2][0] - m[1][0]*m[2][2]) * invDet
	out[1][1] = (m[0][0]*m[2][2] - m[0][2]*m[2][0]) * invDet
	out[1][2] = (m[0][2]*m[1][0] - m[0][0]*m[1][2]) * invDet
	out[2][0] = (m[1][0]*m[2][1] - m[1][1]*m[2][0]) * invDet
	out[2][1] = (m[0][1]*m[2][0] - m[0][0]*m[2][1]) * invDet
	out[2][2] = (m[0][0]*m[1][1] - m[0][1]*m[1][0]) * invDet
	return out, nil
}

// ekfError is a simple error type for EKF-internal failures.
type ekfError struct{ msg string }

func (e *ekfError) Error() string { return "ekf: " + e.msg }

// TrackManager maintains EKF tracks for all known aircraft.
// It is safe for concurrent use.
type TrackManager struct {
	mu     sync.Mutex
	tracks map[string]*Track
}

// NewTrackManager creates an empty TrackManager.
func NewTrackManager() *TrackManager {
	return &TrackManager{
		tracks: make(map[string]*Track),
	}
}

// ProcessFix ingests a new MLAT position fix for the given ICAO address.
// It creates a new track on first contact or predicts+updates an existing one.
// gdop and residual are forwarded to Update for adaptive measurement noise weighting.
// Returns the smoothed position after the update, or nil if the update was gated out.
func (tm *TrackManager) ProcessFix(icao string, pos *Position, t time.Time, gdop, residual float64) *SmoothedPosition {
	tm.mu.Lock()
	defer tm.mu.Unlock()

	tr, exists := tm.tracks[icao]
	if !exists {
		tr = newTrack(icao, pos, t)
		tm.tracks[icao] = tr
		return tr.GetSmoothedPosition(t)
	}

	dt := t.Sub(tr.LastUpdate).Seconds()
	if dt < 0 {
		// Out-of-order measurement; ignore.
		return nil
	}
	if dt > trackPruneTimeout.Seconds() {
		// Gap too large; reset the track rather than extrapolating wildly.
		tr = newTrack(icao, pos, t)
		tm.tracks[icao] = tr
		return tr.GetSmoothedPosition(t)
	}

	tr.Predict(dt)
	accepted := tr.Update(pos, t, gdop, residual)
	if !accepted {
		return nil
	}

	return tr.GetSmoothedPosition(t)
}

// Prune removes tracks that have not been updated within trackPruneTimeout.
// Call periodically (e.g., once per second) to reclaim memory.
func (tm *TrackManager) Prune(now time.Time) {
	tm.mu.Lock()
	defer tm.mu.Unlock()

	for icao, tr := range tm.tracks {
		if now.Sub(tr.LastUpdate) > trackPruneTimeout {
			delete(tm.tracks, icao)
		}
	}
}

// GetTrack returns the current track for an ICAO address, or nil if not found.
func (tm *TrackManager) GetTrack(icao string) *Track {
	tm.mu.Lock()
	defer tm.mu.Unlock()
	return tm.tracks[icao]
}

// ActiveCount returns the number of currently tracked aircraft.
func (tm *TrackManager) ActiveCount() int {
	tm.mu.Lock()
	defer tm.mu.Unlock()
	return len(tm.tracks)
}
