package mlat

import (
	"math"
	"sync"
)

// Clock synchronisation constants.
//
// Measurement noise variance R = (5e-6)^2 = 25e-12 s^2.
// This matches typical SDR timestamping jitter of ~5 µs 1-sigma.
const clockMeasNoise = 25e-12 // s^2

// Drift process noise Q_drift per update interval.
// Allan deviation ~1e-9 at τ=1 s implies Q_drift ~1e-18 s^2/s.
const clockDriftProcessNoise = 1e-18 // s^2 per second of elapsed time

// outlierGateSigma is the number of standard deviations beyond which an
// observation is considered an outlier and rejected.
const outlierGateSigma = 3.5

// outlierResetThreshold is the number of consecutive outliers that triggers
// a full filter reset (loss of track).
const outlierResetThreshold = 5

// minObsForValid is the minimum number of accepted observations required
// before the ClockPair is considered calibrated for use.
const minObsForValid = 3

// ClockPair tracks the time offset and frequency drift between two sensors
// (identified by their SensorIDs) using a 2-state linear Kalman filter.
//
// State vector: x = [offset (s), drift (s/s)]
//   - offset: sensor_a_corrected_time - sensor_b_corrected_time
//   - drift:  d(offset)/d(time) (dimensionless frequency ratio)
//
// The measurement model is z = offset, H = [1, dt] where dt is the elapsed
// time since the last observation (accounts for drift accumulation).
type ClockPair struct {
	SensorA int64
	SensorB int64

	// KF state: [offset_s, drift_s_per_s]
	x [2]float64

	// KF covariance matrix 2x2
	P [2][2]float64

	// time of the last accepted observation (nanoseconds since midnight,
	// stored as float64 seconds for convenience)
	lastObsTimeSec float64

	// number of accepted observations
	obsCount int

	// consecutive outlier counter
	consecutiveOutliers int

	// whether the filter has been seeded at least once
	seeded bool
}

// newClockPair creates a ClockPair for the given sensor IDs with the design
// prior covariance:
//
//	P0 = [[2.5e-9, 0], [0, 1e-12]]
//
// The initial state is zero (offset=0, drift=0).
func newClockPair(sensorA, sensorB int64) *ClockPair {
	cp := &ClockPair{
		SensorA: sensorA,
		SensorB: sensorB,
	}
	cp.resetFilter()
	return cp
}

// resetFilter resets the KF to the design prior, discarding any accumulated
// calibration. Called on construction and after too many consecutive outliers.
func (cp *ClockPair) resetFilter() {
	cp.x = [2]float64{0.0, 0.0}
	cp.P = [2][2]float64{
		{2.5e-9, 0.0},
		{0.0, 1e-12},
	}
	cp.seeded = false
	cp.obsCount = 0
	cp.consecutiveOutliers = 0
	cp.lastObsTimeSec = 0.0
}

// IsValid returns true when the filter has absorbed enough observations to be
// trusted for timestamp correction.
func (cp *ClockPair) IsValid() bool {
	return cp.obsCount >= minObsForValid
}

// ObservationCount returns the number of accepted observations so far.
func (cp *ClockPair) ObservationCount() int {
	return cp.obsCount
}

// Offset returns the current best-estimate of the time offset (seconds) such
// that:
//
//	t_a_corrected = t_a_raw - Offset()  (to align a onto b's timescale)
//
// Call IsValid() first; the returned value is meaningless if the filter has
// not been seeded.
func (cp *ClockPair) Offset() float64 {
	return cp.x[0]
}

// Drift returns the current best-estimate of the clock drift (seconds per
// second, dimensionless frequency offset) between the two sensors.
func (cp *ClockPair) Drift() float64 {
	return cp.x[1]
}

// OffsetUncertaintySec returns the 1-sigma standard deviation of the offset
// estimate in seconds (square root of P[0][0]).
func (cp *ClockPair) OffsetUncertaintySec() float64 {
	return math.Sqrt(math.Max(0, cp.P[0][0]))
}

// Update feeds a new offset observation into the Kalman filter.
//
//	obsOffset: measured time offset (corrected_a - corrected_b) in seconds
//	obsTimeSec: the reference time at which this observation was made (seconds
//	            since any epoch; must be monotonically non-decreasing).
//
// Returns true if the observation was accepted, false if it was an outlier.
func (cp *ClockPair) Update(obsOffset, obsTimeSec float64) bool {
	if !cp.seeded {
		// First observation: initialise state directly.
		cp.x[0] = obsOffset
		cp.x[1] = 0.0
		cp.lastObsTimeSec = obsTimeSec
		cp.seeded = true
		cp.obsCount++
		cp.consecutiveOutliers = 0
		return true
	}

	dt := obsTimeSec - cp.lastObsTimeSec
	if dt < 0 {
		// Non-monotonic time; ignore.
		return false
	}

	// --- Predict step ---
	// State transition: x_pred = F * x
	//   F = [[1, dt], [0, 1]]
	xPred0 := cp.x[0] + dt*cp.x[1]
	xPred1 := cp.x[1]

	// Process noise Q for this interval:
	//   Q_offset = Q_drift * dt^2  (drift integrated over interval)
	//   Q_drift  = Q_drift_psd * dt
	//   Cross-term Q_od = Q_drift_psd * dt^2 / 2
	//
	// Using van Loan's formula for continuous-time process noise:
	//   Q = [[Q_drift_psd*dt^3/3, Q_drift_psd*dt^2/2],
	//        [Q_drift_psd*dt^2/2, Q_drift_psd*dt    ]]
	dt2 := dt * dt
	dt3 := dt2 * dt
	q00 := clockDriftProcessNoise * dt3 / 3.0
	q01 := clockDriftProcessNoise * dt2 / 2.0
	q11 := clockDriftProcessNoise * dt

	// Propagate covariance: P_pred = F * P * F' + Q
	// With F = [[1,dt],[0,1]] this expands to:
	//   P_pred[0][0] = P[0][0] + dt*(P[1][0]+P[0][1]) + dt^2*P[1][1] + q00
	//   P_pred[0][1] = P[0][1] + dt*P[1][1] + q01
	//   P_pred[1][0] = P[1][0] + dt*P[1][1] + q01
	//   P_pred[1][1] = P[1][1] + q11
	p00 := cp.P[0][0] + dt*(cp.P[1][0]+cp.P[0][1]) + dt2*cp.P[1][1] + q00
	p01 := cp.P[0][1] + dt*cp.P[1][1] + q01
	p10 := cp.P[1][0] + dt*cp.P[1][1] + q01
	p11 := cp.P[1][1] + q11

	// --- Innovation and gating ---
	// Measurement model: z = offset = H * x_pred,  H = [1, 0]
	innov := obsOffset - xPred0

	// Innovation variance S = H * P_pred * H' + R = P_pred[0][0] + R
	S := p00 + clockMeasNoise

	// Gate: |innov| < gate_sigma * sqrt(S)
	gate := outlierGateSigma * math.Sqrt(S)
	if math.Abs(innov) > gate {
		cp.consecutiveOutliers++
		if cp.consecutiveOutliers >= outlierResetThreshold {
			cp.resetFilter()
		}
		return false
	}
	cp.consecutiveOutliers = 0

	// --- Update step ---
	// Kalman gain K = P_pred * H' / S = [p00, p10]' / S
	k0 := p00 / S
	k1 := p10 / S

	// State update: x = x_pred + K * innov
	cp.x[0] = xPred0 + k0*innov
	cp.x[1] = xPred1 + k1*innov

	// Covariance update (Joseph form for numerical stability):
	//   P = (I - K*H) * P_pred * (I - K*H)' + K*R*K'
	// With H = [1,0]:
	//   A = I - K*H = [[1-k0, 0], [-k1, 1]]
	//   A * P_pred * A':
	a00 := 1.0 - k0
	// a01 = 0, a10 = -k1, a11 = 1

	// AP = A * P_pred
	ap00 := a00*p00 // + 0*p10
	ap01 := a00*p01 // + 0*p11
	ap10 := -k1*p00 + p10
	ap11 := -k1*p01 + p11

	// APAt = AP * A'
	// A' = [[1-k0, -k1], [0, 1]]
	apat00 := ap00*a00 + ap01*(-k1)
	apat01 := ap00*0 + ap01*1 // = ap01
	apat10 := ap10*a00 + ap11*(-k1)
	apat11 := ap10*0 + ap11*1 // = ap11
	_ = apat01

	// KRKt = K * R * K' = R * [k0^2, k0*k1; k0*k1, k1^2]
	krkt00 := clockMeasNoise * k0 * k0
	krkt01 := clockMeasNoise * k0 * k1
	krkt11 := clockMeasNoise * k1 * k1

	cp.P[0][0] = apat00 + krkt00
	cp.P[0][1] = ap01 + krkt01
	cp.P[1][0] = apat10 + krkt01
	cp.P[1][1] = apat11 + krkt11

	// Symmetrise to suppress floating-point drift.
	sym := (cp.P[0][1] + cp.P[1][0]) * 0.5
	cp.P[0][1] = sym
	cp.P[1][0] = sym

	cp.lastObsTimeSec = obsTimeSec
	cp.obsCount++
	return true
}

// PredictOffset returns the predicted time offset at the given time, using the
// current state and drift to extrapolate forward.
func (cp *ClockPair) PredictOffset(atTimeSec float64) float64 {
	if !cp.seeded {
		return 0.0
	}
	dt := atTimeSec - cp.lastObsTimeSec
	return cp.x[0] + cp.x[1]*dt
}

// ClockCalibrator manages ClockPair Kalman filters for all sensor pairs and
// uses DF17/DF18 ADS-B messages with known positions as calibration beacons.
//
// It is safe for concurrent use.
type ClockCalibrator struct {
	mu    sync.RWMutex
	pairs map[pairKey]*ClockPair

	// refLat/refLon are used for CPR decoding of ADS-B positions (sensor centroid).
	refLat float64
	refLon float64
}

// pairKey uniquely identifies an ordered sensor pair (smaller ID first).
type pairKey struct {
	lo, hi int64
}

func makePairKey(a, b int64) pairKey {
	if a <= b {
		return pairKey{a, b}
	}
	return pairKey{b, a}
}

// NewClockCalibrator creates a ClockCalibrator with the given reference
// geodetic position (typically the centroid of all sensors) for CPR decoding.
func NewClockCalibrator(refLat, refLon float64) *ClockCalibrator {
	return &ClockCalibrator{
		pairs:  make(map[pairKey]*ClockPair),
		refLat: refLat,
		refLon: refLon,
	}
}

// getOrCreatePair returns the ClockPair for (a,b), creating it if necessary.
// Caller must hold cc.mu (write lock).
func (cc *ClockCalibrator) getOrCreatePair(a, b int64) *ClockPair {
	k := makePairKey(a, b)
	cp, ok := cc.pairs[k]
	if !ok {
		cp = newClockPair(k.lo, k.hi)
		cc.pairs[k] = cp
	}
	return cp
}

// ProcessBeacon ingests a set of SensorReadings for a single ADS-B message
// whose position is known (supplied via adsb).
//
// For each sensor pair (a, b) in the readings, it computes:
//
//	propagation_delay_a = distance(sensor_a, aircraft) / c
//	propagation_delay_b = distance(sensor_b, aircraft) / c
//	corrected_a = t_a_raw - propagation_delay_a
//	corrected_b = t_b_raw - propagation_delay_b
//	offset = corrected_a - corrected_b
//
// and feeds the offset into the ClockPair KF for that sensor pair.
//
// The reference time used for the KF is the average of the raw reception
// times across all sensors, converted to seconds.
func (cc *ClockCalibrator) ProcessBeacon(readings []SensorReading, adsb *ADSBPosition) {
	if len(readings) < 2 || adsb == nil {
		return
	}

	// Pre-compute aircraft ECEF position once.
	acX, acY, acZ := LatLonAltToECEF(adsb.Latitude, adsb.Longitude, adsb.Altitude)

	type corrected struct {
		sensorID   int64
		corrTimeS  float64 // propagation-delay-corrected reception time (seconds)
		rawTimeSec float64
	}

	corr := make([]corrected, 0, len(readings))
	for _, r := range readings {
		sX, sY, sZ := LatLonAltToECEF(r.Latitude, r.Longitude, r.Altitude)
		dx := acX - sX
		dy := acY - sY
		dz := acZ - sZ
		dist := math.Sqrt(dx*dx + dy*dy + dz*dz)
		propDelaySec := dist / speedOfLight

		rawSec := float64(r.Timestamp) * 1e-9
		corrSec := rawSec - propDelaySec
		corr = append(corr, corrected{
			sensorID:   r.SensorID,
			corrTimeS:  corrSec,
			rawTimeSec: rawSec,
		})
	}

	// Compute a reference time for the KF (average raw time in seconds).
	var sumRaw float64
	for _, c := range corr {
		sumRaw += c.rawTimeSec
	}
	refTimeSec := sumRaw / float64(len(corr))

	cc.mu.Lock()
	defer cc.mu.Unlock()

	// Feed every unique pair.
	for i := 0; i < len(corr); i++ {
		for j := i + 1; j < len(corr); j++ {
			a := corr[i]
			b := corr[j]

			// Maintain canonical ordering: the pair key has lo <= hi, so
			// offset is always corrected[lo] - corrected[hi].
			var obsOffset float64
			var loID, hiID int64
			if a.sensorID <= b.sensorID {
				loID, hiID = a.sensorID, b.sensorID
				obsOffset = a.corrTimeS - b.corrTimeS
			} else {
				loID, hiID = b.sensorID, a.sensorID
				obsOffset = b.corrTimeS - a.corrTimeS
			}

			cp := cc.getOrCreatePair(loID, hiID)
			cp.Update(obsOffset, refTimeSec)
		}
	}
}

// ProcessBeaconFromRaw attempts to decode an ADS-B position from the raw
// Mode-S bytes embedded in the readings, then calls ProcessBeacon if
// successful. All readings must carry the same Mode-S message bytes.
func (cc *ClockCalibrator) ProcessBeaconFromRaw(readings []SensorReading) {
	if len(readings) < 2 {
		return
	}
	raw := readings[0].ModeS
	if len(raw) == 0 {
		return
	}
	adsb := ExtractADSBPosition(raw, cc.refLat, cc.refLon)
	if adsb == nil {
		return
	}
	cc.ProcessBeacon(readings, adsb)
}

// GetPair returns the ClockPair for the given sensor IDs, or nil if no
// observations have been recorded for that pair.
func (cc *ClockCalibrator) GetPair(sensorA, sensorB int64) *ClockPair {
	cc.mu.RLock()
	defer cc.mu.RUnlock()
	k := makePairKey(sensorA, sensorB)
	return cc.pairs[k]
}

// OffsetBetween returns the estimated time offset (seconds) such that:
//
//	t_a_corrected = t_a_raw - OffsetBetween(a, b)
//
// and false if the pair is uncalibrated (not enough observations yet).
//
// atTimeSec is the reference time at which the offset is evaluated (for
// drift extrapolation).
func (cc *ClockCalibrator) OffsetBetween(sensorA, sensorB int64, atTimeSec float64) (float64, bool) {
	cc.mu.RLock()
	defer cc.mu.RUnlock()

	k := makePairKey(sensorA, sensorB)
	cp, ok := cc.pairs[k]
	if !ok || !cp.IsValid() {
		return 0, false
	}

	offset := cp.PredictOffset(atTimeSec)

	// If the canonical pair is (b, a) instead of (a, b) we need to negate.
	if sensorA > sensorB {
		offset = -offset
	}
	return offset, true
}

// NormalizeTimestamps applies clock corrections to a set of SensorReadings
// for the same aircraft message so that all timestamps are expressed on the
// same timescale as the chosen reference sensor.
//
// Algorithm:
//  1. Pick the reference sensor as the one with the highest number of valid
//     calibrated pairs to other sensors in this reading set (best-connected).
//  2. For each non-reference sensor r, compute the corrected timestamp:
//     t_corrected = t_raw - offset(r, ref, atTime)
//  3. Return a copy of the readings with corrected timestamps.
//
// Readings for which no calibration data is available are left unchanged
// (their raw timestamps are used as-is).
func (cc *ClockCalibrator) NormalizeTimestamps(readings []SensorReading) []SensorReading {
	if len(readings) == 0 {
		return readings
	}
	if len(readings) == 1 {
		out := make([]SensorReading, 1)
		out[0] = readings[0]
		return out
	}

	// Determine reference time as the median raw time in seconds.
	rawTimes := make([]float64, len(readings))
	for i, r := range readings {
		rawTimes[i] = float64(r.Timestamp) * 1e-9
	}
	atTimeSec := median(rawTimes)

	cc.mu.RLock()
	defer cc.mu.RUnlock()

	// Count valid calibrated pairs for each sensor within this reading set.
	ids := make([]int64, len(readings))
	for i, r := range readings {
		ids[i] = r.SensorID
	}

	validCount := make([]int, len(readings))
	for i := 0; i < len(readings); i++ {
		for j := 0; j < len(readings); j++ {
			if i == j {
				continue
			}
			k := makePairKey(ids[i], ids[j])
			cp, ok := cc.pairs[k]
			if ok && cp.IsValid() {
				validCount[i]++
			}
		}
	}

	// Choose reference sensor as the one with the most valid pairs.
	refIdx := 0
	for i := 1; i < len(readings); i++ {
		if validCount[i] > validCount[refIdx] {
			refIdx = i
		}
	}
	refID := ids[refIdx]

	// Build corrected readings.
	out := make([]SensorReading, len(readings))
	for i, r := range readings {
		out[i] = r
		if i == refIdx {
			continue // reference sensor needs no correction
		}

		// offset = corrected_sensor - corrected_ref
		// so: t_sensor_on_ref_scale = t_sensor_raw - offset(sensor, ref)
		k := makePairKey(r.SensorID, refID)
		cp, ok := cc.pairs[k]
		if !ok || !cp.IsValid() {
			// No calibration data; leave timestamp unchanged.
			continue
		}

		offsetSec := cp.PredictOffset(atTimeSec)
		// Canonical pair has lo ID first; offset = corrected[lo] - corrected[hi].
		// We want offset(sensor, ref) = corrected_sensor - corrected_ref.
		if r.SensorID > refID {
			offsetSec = -offsetSec
		}

		// Apply: t_corrected = t_raw - offset_vs_ref  (in nanoseconds)
		corrNs := float64(r.Timestamp) - offsetSec*1e9
		// Clamp to non-negative to avoid uint64 wrap.
		if corrNs < 0 {
			corrNs = 0
		}
		out[i].Timestamp = uint64(math.Round(corrNs))
	}

	return out
}

// CalibrationSummary holds a brief summary of calibration health for a pair.
type CalibrationSummary struct {
	SensorA        int64
	SensorB        int64
	OffsetSec      float64
	DriftSec       float64
	UncertaintySec float64
	ObsCount       int
	Valid          bool
}

// Summary returns calibration summaries for all tracked sensor pairs.
func (cc *ClockCalibrator) Summary() []CalibrationSummary {
	cc.mu.RLock()
	defer cc.mu.RUnlock()

	out := make([]CalibrationSummary, 0, len(cc.pairs))
	for _, cp := range cc.pairs {
		out = append(out, CalibrationSummary{
			SensorA:        cp.SensorA,
			SensorB:        cp.SensorB,
			OffsetSec:      cp.Offset(),
			DriftSec:       cp.Drift(),
			UncertaintySec: cp.OffsetUncertaintySec(),
			ObsCount:       cp.ObservationCount(),
			Valid:          cp.IsValid(),
		})
	}
	return out
}

// median returns the median value of a float64 slice without modifying it.
// For an even-length slice the lower median is returned.
func median(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	tmp := make([]float64, len(vals))
	copy(tmp, vals)
	// Partial sort: find the middle element.
	n := len(tmp)
	mid := n / 2
	// Simple selection for small n (readings rarely exceed ~10).
	for i := 0; i <= mid; i++ {
		minIdx := i
		for j := i + 1; j < n; j++ {
			if tmp[j] < tmp[minIdx] {
				minIdx = j
			}
		}
		tmp[i], tmp[minIdx] = tmp[minIdx], tmp[i]
	}
	return tmp[mid]
}
