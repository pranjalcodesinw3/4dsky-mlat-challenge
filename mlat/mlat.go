package mlat

import (
	"fmt"
	"math"
	"sort"
)

// Position represents a calculated aircraft position
type Position struct {
	Latitude  float64
	Longitude float64
	Altitude  float64
	GDOP      float64 // Geometric Dilution of Precision
	Residual  float64 // RMS residual of the solution (meters)
	NumSensor int
}

// ADSBPosition holds a GPS position decoded from a DF17/DF18 ADS-B message.
type ADSBPosition struct {
	Latitude  float64
	Longitude float64
	Altitude  float64 // meters
	HasAlt    bool
}

// SensorReading represents a single sensor's reception of an aircraft signal
type SensorReading struct {
	SensorID  int64
	Latitude  float64
	Longitude float64
	Altitude  float64
	Timestamp uint64 // nanoseconds since midnight
	ModeS     []byte
	ICAOAddr  string
}

// WGS84 ellipsoid constants
const (
	wgs84A  = 6378137.0            // semi-major axis (meters)
	wgs84F  = 1.0 / 298.257223563 // flattening
	wgs84E2 = 2*wgs84F - wgs84F*wgs84F
	wgs84B  = wgs84A * (1 - wgs84F)

	speedOfLight = 299792458.0 // m/s

	maxGDOP     = 100.0   // relaxed for clustered sensor geometry
	maxResidual = 15000.0 // reject solutions with >15km RMS residual
)

// CalculatePositionFrischTOA uses the Frisch TOA formulation which eliminates
// transmission time t0 analytically, reducing the 4D problem to 3D.
// This is superior to TDOA for clustered sensor geometries.
// Reference: Frisch (2017), also used by top competitor (Satianurag/mlat).
func CalculatePositionFrischTOA(readings []SensorReading) (*Position, error) {
	if len(readings) < 4 {
		return nil, nil
	}

	sorted := make([]SensorReading, len(readings))
	copy(sorted, readings)
	sort.Slice(sorted, func(i, j int) bool {
		return sorted[i].Timestamp < sorted[j].Timestamp
	})

	n := len(sorted)
	sx, sy, sz := sensorsToECEF(sorted)

	// Timestamps in seconds
	t := make([]float64, n)
	for i := range sorted {
		t[i] = float64(sorted[i].Timestamp) * 1e-9
	}

	// Initial estimate
	var sumLat, sumLon float64
	for _, r := range sorted {
		sumLat += r.Latitude
		sumLon += r.Longitude
	}
	estLat := sumLat / float64(n)
	estLon := sumLon / float64(n)
	estX, estY, estZ := LatLonAltToECEF(estLat, estLon, 10000.0)
	_, _, altPriorZ := LatLonAltToECEF(estLat, estLon, 10000.0)
	altWeight := 5000.0 / math.Max(1, float64(n-3))

	// Frisch TOA iteration: minimize sum((t_i - t0_hat - d_i/c)^2)
	// where t0_hat(x) = mean(t_i - d_i(x)/c)
	for iter := 0; iter < 50; iter++ {
		d := make([]float64, n)
		for i := 0; i < n; i++ {
			dx := estX - sx[i]
			dy := estY - sy[i]
			dz := estZ - sz[i]
			d[i] = math.Sqrt(dx*dx + dy*dy + dz*dz)
			if d[i] < 1.0 {
				d[i] = 1.0
			}
		}

		// Compute t0_hat = mean(t_i - d_i/c)
		var t0Sum float64
		for i := 0; i < n; i++ {
			t0Sum += t[i] - d[i]/speedOfLight
		}
		t0Hat := t0Sum / float64(n)

		// Build Jacobian and residual for TOA equations
		// f_i(x) = d_i(x)/c - (t_i - t0_hat) = 0
		// df_i/dx = (1/c) * [(x-sx_i)/d_i - 1/n * sum((x-sx_j)/d_j)]
		totalEqs := n + 1 // n TOA equations + 1 altitude regularization
		J := make([][]float64, totalEqs)
		res := make([]float64, totalEqs)

		// Precompute mean direction cosines
		var meanDx, meanDy, meanDz float64
		for i := 0; i < n; i++ {
			meanDx += (estX - sx[i]) / d[i]
			meanDy += (estY - sy[i]) / d[i]
			meanDz += (estZ - sz[i]) / d[i]
		}
		meanDx /= float64(n)
		meanDy /= float64(n)
		meanDz /= float64(n)

		for i := 0; i < n; i++ {
			J[i] = make([]float64, 3)
			// Jacobian: derivative of (d_i/c - (t_i - t0_hat)) w.r.t. x,y,z
			// = (1/c) * [(x-sx_i)/d_i - meanDx]  (because t0_hat depends on x)
			J[i][0] = ((estX-sx[i])/d[i] - meanDx) / speedOfLight
			J[i][1] = ((estY-sy[i])/d[i] - meanDy) / speedOfLight
			J[i][2] = ((estZ-sz[i])/d[i] - meanDz) / speedOfLight

			// Residual: d_i/c - (t_i - t0_hat)
			res[i] = d[i]/speedOfLight - (t[i] - t0Hat)
		}

		// Altitude regularization
		J[n] = []float64{0, 0, 1.0 / altWeight}
		res[n] = (estZ - altPriorZ) / altWeight

		// Normal equations
		JtJ := make([][]float64, 3)
		JtR := make([]float64, 3)
		for i := 0; i < 3; i++ {
			JtJ[i] = make([]float64, 3)
			for j := 0; j < 3; j++ {
				for k := 0; k < totalEqs; k++ {
					JtJ[i][j] += J[k][i] * J[k][j]
				}
			}
			for k := 0; k < totalEqs; k++ {
				JtR[i] += J[k][i] * res[k]
			}
		}

		delta, err := solve3x3(JtJ, JtR)
		if err != nil {
			break
		}

		stepNorm := math.Sqrt(delta[0]*delta[0] + delta[1]*delta[1] + delta[2]*delta[2])
		damping := 1.0
		if stepNorm > 100000 {
			damping = 100000 / stepNorm
		}

		estX -= damping * delta[0]
		estY -= damping * delta[1]
		estZ -= damping * delta[2]

		if stepNorm*damping < 1.0 {
			break
		}
	}

	lat, lon, alt := ECEFToLatLonAlt(estX, estY, estZ)

	if math.IsNaN(lat) || math.IsNaN(lon) || math.IsNaN(alt) {
		return nil, fmt.Errorf("NaN in solution")
	}
	if lat < -90 || lat > 90 || lon < -180 || lon > 180 {
		return nil, fmt.Errorf("solution out of bounds: lat=%.2f lon=%.2f", lat, lon)
	}
	if alt < -500 || alt > 50000 {
		return nil, fmt.Errorf("altitude out of bounds: %.0f m", alt)
	}

	// Compute TOA residual
	d := make([]float64, n)
	var t0Sum float64
	for i := 0; i < n; i++ {
		dx := estX - sx[i]
		dy := estY - sy[i]
		dz := estZ - sz[i]
		d[i] = math.Sqrt(dx*dx + dy*dy + dz*dz)
		t0Sum += t[i] - d[i]/speedOfLight
	}
	t0Hat := t0Sum / float64(n)
	var rmsSum float64
	for i := 0; i < n; i++ {
		diff := (d[i]/speedOfLight - (t[i] - t0Hat)) * speedOfLight // convert to meters
		rmsSum += diff * diff
	}
	rms := math.Sqrt(rmsSum / float64(n))

	if rms > maxResidual {
		return nil, fmt.Errorf("residual too large: %.0f m", rms)
	}

	gdop := computeGDOP(estX, estY, estZ, sx, sy, sz, n)
	if gdop > maxGDOP {
		return nil, fmt.Errorf("GDOP too large: %.1f", gdop)
	}

	return &Position{
		Latitude:  lat,
		Longitude: lon,
		Altitude:  alt,
		GDOP:      gdop,
		Residual:  rms,
		NumSensor: n,
	}, nil
}

// CalculateBestPosition tries all C(n,4) subsets of sensors when n >= 5,
// runs the solver on each, and returns the result with the lowest GDOP.
// This implements the winning strategy from the Discord: pick best-geometry subset.
func CalculateBestPosition(readings []SensorReading) (*Position, error) {
	n := len(readings)
	if n < 4 {
		return nil, nil
	}
	if n == 4 {
		// Try both solvers, return best
		pos1, _ := CalculatePositionFrischTOA(readings)
		pos2, _ := CalculatePosition(readings)
		if pos1 != nil && pos2 != nil {
			if pos1.GDOP <= pos2.GDOP {
				return pos1, nil
			}
			return pos2, nil
		}
		if pos1 != nil {
			return pos1, nil
		}
		return pos2, nil
	}

	var best *Position
	var lastErr error

	// Try Frisch TOA on full set (primary solver)
	if pos, err := CalculatePositionFrischTOA(readings); err == nil && pos != nil {
		best = pos
	} else {
		lastErr = err
	}

	// Also try TDOA on full set
	if pos, err := CalculatePosition(readings); err == nil && pos != nil {
		if best == nil || pos.GDOP < best.GDOP {
			best = pos
		}
	}

	// Try all 4-sensor subsets with Frisch TOA (C(9,4)=126, still fast)
	for i0 := 0; i0 < n-3; i0++ {
		for i1 := i0 + 1; i1 < n-2; i1++ {
			for i2 := i1 + 1; i2 < n-1; i2++ {
				for i3 := i2 + 1; i3 < n; i3++ {
					subset := []SensorReading{readings[i0], readings[i1], readings[i2], readings[i3]}
					pos, _ := CalculatePositionFrischTOA(subset)
					if pos != nil && (best == nil || pos.GDOP < best.GDOP) {
						best = pos
					}
				}
			}
		}
	}

	// Try (n-1)-sensor subsets (drop worst sensor)
	for skip := 0; skip < n; skip++ {
		var subset []SensorReading
		for i, r := range readings {
			if i != skip {
				subset = append(subset, r)
			}
		}
		pos, _ := CalculatePositionFrischTOA(subset)
		if pos != nil && (best == nil || pos.GDOP < best.GDOP) {
			best = pos
		}
	}

	if best != nil {
		return best, nil
	}
	return nil, lastErr
}

// CalculatePositionWithHint uses a known approximate position (e.g. from ADS-B)
// as the initial estimate instead of the sensor centroid.
func CalculatePositionWithHint(readings []SensorReading, hintLat, hintLon, hintAlt float64) (*Position, error) {
	if len(readings) < 4 {
		return nil, nil
	}

	sorted := make([]SensorReading, len(readings))
	copy(sorted, readings)
	sort.Slice(sorted, func(i, j int) bool {
		return sorted[i].Timestamp < sorted[j].Timestamp
	})

	n := len(sorted)
	sx, sy, sz := sensorsToECEF(sorted)

	preGDOP := computeGeometricGDOP(sx, sy, sz)
	if preGDOP > maxGDOP*2 {
		return nil, fmt.Errorf("pre-screen GDOP hopeless: %.1f", preGDOP)
	}

	tdoa := computeTDOA(sorted)
	estX, estY, estZ := LatLonAltToECEF(hintLat, hintLon, hintAlt)
	_, _, altPriorZ := LatLonAltToECEF(hintLat, hintLon, hintAlt)
	altWeight := 3000.0 / math.Max(1, float64(n-3)) // tighter with hint

	return solveFromInitial(estX, estY, estZ, sx, sy, sz, tdoa, n, altPriorZ, altWeight)
}

// CalculatePosition3SensorAlt solves for aircraft position using exactly 3 sensors
// and a known barometric/Mode-S altitude (meters). The altitude acts as a hard constraint,
// reducing unknowns from 3 (x,y,z) to 2 (lat,lon), making 3 sensors sufficient.
// The altitude is incorporated as a pseudo-measurement with weight 10.0 (tight constraint).
func CalculatePosition3SensorAlt(readings []SensorReading, altitudeM float64) (*Position, error) {
	if len(readings) < 3 {
		return nil, nil
	}

	sorted := make([]SensorReading, len(readings))
	copy(sorted, readings)
	sort.Slice(sorted, func(i, j int) bool {
		return sorted[i].Timestamp < sorted[j].Timestamp
	})

	n := len(sorted)
	sx, sy, sz := sensorsToECEF(sorted)

	// Timestamps in seconds for Frisch TOA
	t := make([]float64, n)
	for i := range sorted {
		t[i] = float64(sorted[i].Timestamp) * 1e-9
	}

	// Initial estimate: centroid of sensors at the known altitude
	var sumLat, sumLon float64
	for _, r := range sorted {
		sumLat += r.Latitude
		sumLon += r.Longitude
	}
	estLat := sumLat / float64(n)
	estLon := sumLon / float64(n)
	estX, estY, estZ := LatLonAltToECEF(estLat, estLon, altitudeM)

	// The altitude constraint weight: tight (10.0 m sigma) so altitude is nearly fixed.
	const altConstraintWeight = 10.0
	_, _, altPriorZ := LatLonAltToECEF(estLat, estLon, altitudeM)

	// Frisch TOA iteration with tight altitude pseudo-measurement
	for iter := 0; iter < 50; iter++ {
		d := make([]float64, n)
		for i := 0; i < n; i++ {
			dx := estX - sx[i]
			dy := estY - sy[i]
			dz := estZ - sz[i]
			d[i] = math.Sqrt(dx*dx + dy*dy + dz*dz)
			if d[i] < 1.0 {
				d[i] = 1.0
			}
		}

		// Frisch t0_hat = mean(t_i - d_i/c)
		var t0Sum float64
		for i := 0; i < n; i++ {
			t0Sum += t[i] - d[i]/speedOfLight
		}
		t0Hat := t0Sum / float64(n)

		// Mean direction cosines for Frisch Jacobian correction
		var meanDx, meanDy, meanDz float64
		for i := 0; i < n; i++ {
			meanDx += (estX - sx[i]) / d[i]
			meanDy += (estY - sy[i]) / d[i]
			meanDz += (estZ - sz[i]) / d[i]
		}
		meanDx /= float64(n)
		meanDy /= float64(n)
		meanDz /= float64(n)

		// n TOA equations + 1 altitude pseudo-measurement
		totalEqs := n + 1
		J := make([][]float64, totalEqs)
		res := make([]float64, totalEqs)

		for i := 0; i < n; i++ {
			J[i] = make([]float64, 3)
			J[i][0] = ((estX-sx[i])/d[i] - meanDx) / speedOfLight
			J[i][1] = ((estY-sy[i])/d[i] - meanDy) / speedOfLight
			J[i][2] = ((estZ-sz[i])/d[i] - meanDz) / speedOfLight
			res[i] = d[i]/speedOfLight - (t[i] - t0Hat)
		}

		// Altitude pseudo-measurement: tight constraint on Z component
		J[n] = []float64{0, 0, 1.0 / altConstraintWeight}
		res[n] = (estZ - altPriorZ) / altConstraintWeight

		// Normal equations
		JtJ := make([][]float64, 3)
		JtR := make([]float64, 3)
		for i := 0; i < 3; i++ {
			JtJ[i] = make([]float64, 3)
			for j := 0; j < 3; j++ {
				for k := 0; k < totalEqs; k++ {
					JtJ[i][j] += J[k][i] * J[k][j]
				}
			}
			for k := 0; k < totalEqs; k++ {
				JtR[i] += J[k][i] * res[k]
			}
		}

		delta, err := solve3x3(JtJ, JtR)
		if err != nil {
			break
		}

		stepNorm := math.Sqrt(delta[0]*delta[0] + delta[1]*delta[1] + delta[2]*delta[2])
		damping := 1.0
		if stepNorm > 100000 {
			damping = 100000 / stepNorm
		}

		estX -= damping * delta[0]
		estY -= damping * delta[1]
		estZ -= damping * delta[2]

		if stepNorm*damping < 1.0 {
			break
		}
	}

	lat, lon, alt := ECEFToLatLonAlt(estX, estY, estZ)

	if math.IsNaN(lat) || math.IsNaN(lon) || math.IsNaN(alt) {
		return nil, fmt.Errorf("3-sensor-alt: NaN in solution")
	}
	if lat < -90 || lat > 90 || lon < -180 || lon > 180 {
		return nil, fmt.Errorf("3-sensor-alt: solution out of bounds: lat=%.2f lon=%.2f", lat, lon)
	}
	if alt < -500 || alt > 50000 {
		return nil, fmt.Errorf("3-sensor-alt: altitude out of bounds: %.0f m", alt)
	}

	// Compute TOA residual
	d := make([]float64, n)
	var t0Sum float64
	for i := 0; i < n; i++ {
		dx := estX - sx[i]
		dy := estY - sy[i]
		dz := estZ - sz[i]
		d[i] = math.Sqrt(dx*dx + dy*dy + dz*dz)
		t0Sum += t[i] - d[i]/speedOfLight
	}
	t0Hat := t0Sum / float64(n)
	var rmsSum float64
	for i := 0; i < n; i++ {
		diff := (d[i]/speedOfLight - (t[i] - t0Hat)) * speedOfLight
		rmsSum += diff * diff
	}
	rms := math.Sqrt(rmsSum / float64(n))

	if rms > maxResidual {
		return nil, fmt.Errorf("3-sensor-alt: residual too large: %.0f m", rms)
	}

	gdop := computeGDOP(estX, estY, estZ, sx, sy, sz, n)
	// GDOP threshold is more relaxed for 3-sensor case since altitude is constrained
	if gdop > maxGDOP*2 {
		return nil, fmt.Errorf("3-sensor-alt: GDOP too large: %.1f", gdop)
	}

	return &Position{
		Latitude:  lat,
		Longitude: lon,
		Altitude:  alt,
		GDOP:      gdop,
		Residual:  rms,
		NumSensor: n,
	}, nil
}

// CalculatePosition performs TDOA multilateration given 4+ sensor readings.
func CalculatePosition(readings []SensorReading) (*Position, error) {
	if len(readings) < 4 {
		return nil, nil
	}

	sorted := make([]SensorReading, len(readings))
	copy(sorted, readings)
	sort.Slice(sorted, func(i, j int) bool {
		return sorted[i].Timestamp < sorted[j].Timestamp
	})

	n := len(sorted)
	sx, sy, sz := sensorsToECEF(sorted)

	// Pre-screen geometry before running expensive solver
	preGDOP := computeGeometricGDOP(sx, sy, sz)
	if preGDOP > maxGDOP*2 {
		return nil, fmt.Errorf("pre-screen GDOP hopeless: %.1f", preGDOP)
	}

	tdoa := computeTDOA(sorted)

	// Initial estimate: centroid of sensors at typical aircraft altitude
	var sumLat, sumLon float64
	for _, r := range sorted {
		sumLat += r.Latitude
		sumLon += r.Longitude
	}
	estLat := sumLat / float64(n)
	estLon := sumLon / float64(n)
	estAlt := 10000.0

	estX, estY, estZ := LatLonAltToECEF(estLat, estLon, estAlt)
	_, _, altPriorZ := LatLonAltToECEF(estLat, estLon, estAlt)
	altWeight := 5000.0 / math.Max(1, float64(n-3))

	return solveFromInitial(estX, estY, estZ, sx, sy, sz, tdoa, n, altPriorZ, altWeight)
}

// sensorsToECEF converts all sensor positions to ECEF coordinates
func sensorsToECEF(readings []SensorReading) ([]float64, []float64, []float64) {
	n := len(readings)
	sx := make([]float64, n)
	sy := make([]float64, n)
	sz := make([]float64, n)
	for i, r := range readings {
		sx[i], sy[i], sz[i] = LatLonAltToECEF(r.Latitude, r.Longitude, r.Altitude)
	}
	return sx, sy, sz
}

// computeTDOA computes TDOA values relative to the first (earliest) reading
func computeTDOA(readings []SensorReading) []float64 {
	n := len(readings)
	tdoa := make([]float64, n)
	for i := 1; i < n; i++ {
		dtNs := float64(readings[i].Timestamp) - float64(readings[0].Timestamp)
		tdoa[i] = dtNs * 1e-9
	}
	return tdoa
}

// solveFromInitial runs the Gauss-Newton TDOA solver from a given ECEF starting point.
func solveFromInitial(estX, estY, estZ float64, sx, sy, sz, tdoa []float64, n int, altPriorZ, altWeight float64) (*Position, error) {
	m := n - 1

	for iter := 0; iter < 50; iter++ {
		d := make([]float64, n)
		for i := 0; i < n; i++ {
			dx := estX - sx[i]
			dy := estY - sy[i]
			dz := estZ - sz[i]
			d[i] = math.Sqrt(dx*dx + dy*dy + dz*dz)
			if d[i] < 1.0 {
				d[i] = 1.0
			}
		}

		totalEqs := m + 1 // m TDOA + 1 altitude regularization
		J := make([][]float64, totalEqs)
		res := make([]float64, totalEqs)

		for i := 0; i < m; i++ {
			idx := i + 1
			J[i] = make([]float64, 3)
			J[i][0] = (estX-sx[idx])/d[idx] - (estX-sx[0])/d[0]
			J[i][1] = (estY-sy[idx])/d[idx] - (estY-sy[0])/d[0]
			J[i][2] = (estZ-sz[idx])/d[idx] - (estZ-sz[0])/d[0]

			expectedRangeDiff := d[idx] - d[0]
			measuredRangeDiff := speedOfLight * tdoa[idx]
			res[i] = expectedRangeDiff - measuredRangeDiff
		}

		// Altitude regularization: soft constraint pulling toward expected altitude
		J[m] = []float64{0, 0, 1.0 / altWeight}
		res[m] = (estZ - altPriorZ) / altWeight

		// Normal equations: (J^T J) delta = J^T res
		JtJ := make([][]float64, 3)
		JtR := make([]float64, 3)
		for i := 0; i < 3; i++ {
			JtJ[i] = make([]float64, 3)
			for j := 0; j < 3; j++ {
				for k := 0; k < totalEqs; k++ {
					JtJ[i][j] += J[k][i] * J[k][j]
				}
			}
			for k := 0; k < totalEqs; k++ {
				JtR[i] += J[k][i] * res[k]
			}
		}

		delta, err := solve3x3(JtJ, JtR)
		if err != nil {
			break
		}

		stepNorm := math.Sqrt(delta[0]*delta[0] + delta[1]*delta[1] + delta[2]*delta[2])
		damping := 1.0
		if stepNorm > 100000 {
			damping = 100000 / stepNorm
		}

		estX -= damping * delta[0]
		estY -= damping * delta[1]
		estZ -= damping * delta[2]

		if stepNorm*damping < 1.0 {
			break
		}
	}

	lat, lon, alt := ECEFToLatLonAlt(estX, estY, estZ)

	if math.IsNaN(lat) || math.IsNaN(lon) || math.IsNaN(alt) {
		return nil, fmt.Errorf("NaN in solution")
	}
	if lat < -90 || lat > 90 || lon < -180 || lon > 180 {
		return nil, fmt.Errorf("solution out of bounds: lat=%.2f lon=%.2f", lat, lon)
	}
	if alt < -500 || alt > 50000 {
		return nil, fmt.Errorf("altitude out of bounds: %.0f m", alt)
	}

	rms := computeRMSResidual(estX, estY, estZ, sx, sy, sz, tdoa, n)
	if rms > maxResidual {
		return nil, fmt.Errorf("residual too large: %.0f m", rms)
	}

	gdop := computeGDOP(estX, estY, estZ, sx, sy, sz, n)
	if gdop > maxGDOP {
		return nil, fmt.Errorf("GDOP too large: %.1f", gdop)
	}

	return &Position{
		Latitude:  lat,
		Longitude: lon,
		Altitude:  alt,
		GDOP:      gdop,
		Residual:  rms,
		NumSensor: n,
	}, nil
}

// computeGeometricGDOP estimates GDOP purely from sensor positions without running
// the solver. Fast pre-screen to skip groups with hopeless geometry.
func computeGeometricGDOP(sx, sy, sz []float64) float64 {
	n := len(sx)
	if n < 2 {
		return 999.0
	}

	// Centroid of sensors, lifted 10km for typical aircraft altitude
	var cx, cy, cz float64
	for i := 0; i < n; i++ {
		cx += sx[i]
		cy += sy[i]
		cz += sz[i]
	}
	cx /= float64(n)
	cy /= float64(n)
	cz /= float64(n)

	r := math.Sqrt(cx*cx + cy*cy + cz*cz)
	if r < 1 {
		return 999.0
	}
	scale := (r + 10000.0) / r
	cx *= scale
	cy *= scale
	cz *= scale

	return computeGDOP(cx, cy, cz, sx, sy, sz, n)
}

// solve3x3 solves a 3x3 linear system using Gaussian elimination with partial pivoting
func solve3x3(A [][]float64, b []float64) ([]float64, error) {
	a := make([][]float64, 3)
	r := make([]float64, 3)
	for i := 0; i < 3; i++ {
		a[i] = make([]float64, 3)
		copy(a[i], A[i])
		r[i] = b[i]
	}

	for col := 0; col < 3; col++ {
		maxVal := math.Abs(a[col][col])
		maxRow := col
		for row := col + 1; row < 3; row++ {
			if math.Abs(a[row][col]) > maxVal {
				maxVal = math.Abs(a[row][col])
				maxRow = row
			}
		}
		if maxVal < 1e-20 {
			return nil, fmt.Errorf("singular matrix")
		}

		a[col], a[maxRow] = a[maxRow], a[col]
		r[col], r[maxRow] = r[maxRow], r[col]

		for row := col + 1; row < 3; row++ {
			factor := a[row][col] / a[col][col]
			for j := col; j < 3; j++ {
				a[row][j] -= factor * a[col][j]
			}
			r[row] -= factor * r[col]
		}
	}

	x := make([]float64, 3)
	for i := 2; i >= 0; i-- {
		x[i] = r[i]
		for j := i + 1; j < 3; j++ {
			x[i] -= a[i][j] * x[j]
		}
		x[i] /= a[i][i]
	}
	return x, nil
}

// computeRMSResidual computes the RMS of TDOA residuals in meters
func computeRMSResidual(ex, ey, ez float64, sx, sy, sz []float64, tdoa []float64, n int) float64 {
	d := make([]float64, n)
	for i := 0; i < n; i++ {
		dx := ex - sx[i]
		dy := ey - sy[i]
		dz := ez - sz[i]
		d[i] = math.Sqrt(dx*dx + dy*dy + dz*dz)
	}

	var sumSq float64
	for i := 1; i < n; i++ {
		expected := d[i] - d[0]
		measured := speedOfLight * tdoa[i]
		diff := expected - measured
		sumSq += diff * diff
	}
	return math.Sqrt(sumSq / float64(n-1))
}

// computeGDOP computes the Geometric Dilution of Precision
func computeGDOP(ex, ey, ez float64, sx, sy, sz []float64, n int) float64 {
	H := make([][]float64, n)
	for i := 0; i < n; i++ {
		dx := sx[i] - ex
		dy := sy[i] - ey
		dz := sz[i] - ez
		r := math.Sqrt(dx*dx + dy*dy + dz*dz)
		if r < 1 {
			r = 1
		}
		H[i] = []float64{dx / r, dy / r, dz / r}
	}

	HtH := make([][]float64, 3)
	for i := 0; i < 3; i++ {
		HtH[i] = make([]float64, 3)
		for j := 0; j < 3; j++ {
			for k := 0; k < n; k++ {
				HtH[i][j] += H[k][i] * H[k][j]
			}
		}
	}

	inv, err := invert3x3(HtH)
	if err != nil {
		return 999.0
	}

	return math.Sqrt(inv[0][0] + inv[1][1] + inv[2][2])
}

func invert3x3(m [][]float64) ([][]float64, error) {
	det := m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1]) -
		m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0]) +
		m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0])

	if math.Abs(det) < 1e-30 {
		return nil, fmt.Errorf("singular")
	}

	inv := make([][]float64, 3)
	for i := range inv {
		inv[i] = make([]float64, 3)
	}

	invDet := 1.0 / det
	inv[0][0] = (m[1][1]*m[2][2] - m[1][2]*m[2][1]) * invDet
	inv[0][1] = (m[0][2]*m[2][1] - m[0][1]*m[2][2]) * invDet
	inv[0][2] = (m[0][1]*m[1][2] - m[0][2]*m[1][1]) * invDet
	inv[1][0] = (m[1][2]*m[2][0] - m[1][0]*m[2][2]) * invDet
	inv[1][1] = (m[0][0]*m[2][2] - m[0][2]*m[2][0]) * invDet
	inv[1][2] = (m[0][2]*m[1][0] - m[0][0]*m[1][2]) * invDet
	inv[2][0] = (m[1][0]*m[2][1] - m[1][1]*m[2][0]) * invDet
	inv[2][1] = (m[0][1]*m[2][0] - m[0][0]*m[2][1]) * invDet
	inv[2][2] = (m[0][0]*m[1][1] - m[0][1]*m[1][0]) * invDet

	return inv, nil
}

// LatLonAltToECEF converts geodetic coordinates to Earth-Centered Earth-Fixed
func LatLonAltToECEF(lat, lon, alt float64) (x, y, z float64) {
	latRad := lat * math.Pi / 180.0
	lonRad := lon * math.Pi / 180.0

	sinLat := math.Sin(latRad)
	cosLat := math.Cos(latRad)
	sinLon := math.Sin(lonRad)
	cosLon := math.Cos(lonRad)

	N := wgs84A / math.Sqrt(1-wgs84E2*sinLat*sinLat)

	x = (N + alt) * cosLat * cosLon
	y = (N + alt) * cosLat * sinLon
	z = (N*(1-wgs84E2) + alt) * sinLat
	return
}

// ECEFToLatLonAlt converts ECEF to geodetic coordinates (Bowring's method)
func ECEFToLatLonAlt(x, y, z float64) (lat, lon, alt float64) {
	lon = math.Atan2(y, x) * 180.0 / math.Pi
	p := math.Sqrt(x*x + y*y)

	theta := math.Atan2(z*wgs84A, p*wgs84B)
	latRad := math.Atan2(
		z+wgs84E2/(1-wgs84E2)*wgs84A*wgs84A/wgs84B*math.Pow(math.Sin(theta), 3),
		p-wgs84E2*wgs84A*math.Pow(math.Cos(theta), 3),
	)

	for i := 0; i < 5; i++ {
		sinLat := math.Sin(latRad)
		N := wgs84A / math.Sqrt(1-wgs84E2*sinLat*sinLat)
		latRad = math.Atan2(z+wgs84E2*N*sinLat, p)
	}

	sinLat := math.Sin(latRad)
	N := wgs84A / math.Sqrt(1-wgs84E2*sinLat*sinLat)
	cosLat := math.Cos(latRad)
	if math.Abs(cosLat) > 1e-10 {
		alt = p/cosLat - N
	} else {
		alt = math.Abs(z)/math.Abs(sinLat) - N*(1-wgs84E2)
	}
	lat = latRad * 180.0 / math.Pi
	return
}

// ExtractICAO extracts the 24-bit ICAO address from a Mode-S message.
func ExtractICAO(rawModeS []byte) string {
	if len(rawModeS) < 4 {
		return ""
	}
	df := (rawModeS[0] >> 3) & 0x1F

	switch df {
	case 11, 17, 18:
		return fmt.Sprintf("%02x%02x%02x", rawModeS[1], rawModeS[2], rawModeS[3])
	}
	return ""
}

// ExtractADSBPosition decodes a GPS position from a DF17/DF18 ADS-B message.
// Requires a reference position (sensor centroid) to resolve CPR ambiguity.
func ExtractADSBPosition(rawModeS []byte, refLat, refLon float64) *ADSBPosition {
	if len(rawModeS) < 11 {
		return nil
	}
	df := (rawModeS[0] >> 3) & 0x1F
	if df != 17 && df != 18 {
		return nil
	}

	// ME field: bytes 4-10
	typecode := (rawModeS[4] >> 3) & 0x1F

	// Only handle airborne position messages
	if typecode < 9 || (typecode > 18 && typecode < 20) || typecode > 22 {
		return nil
	}

	// Altitude: 12-bit field
	altCode := (int(rawModeS[5])<<4 | int(rawModeS[6])>>4) & 0xFFF
	alt := decodeAltCode(altCode, typecode)

	// CPR format flag
	cprF := int((rawModeS[6] >> 2) & 1)

	// CPR latitude: 17 bits
	cprLat := (int(rawModeS[6])&0x3)<<15 | int(rawModeS[7])<<7 | int(rawModeS[8])>>1
	// CPR longitude: 17 bits
	cprLon := (int(rawModeS[8])&0x1)<<16 | int(rawModeS[9])<<8 | int(rawModeS[10])

	lat, lon, ok := decodeCPRLocal(cprLat, cprLon, cprF, refLat, refLon)
	if !ok {
		return nil
	}

	return &ADSBPosition{
		Latitude:  lat,
		Longitude: lon,
		Altitude:  alt,
		HasAlt:    alt > -500,
	}
}

func decodeAltCode(altCode int, typecode byte) float64 {
	if typecode >= 20 {
		return float64(altCode) * 0.3048 // GNSS alt in feet to meters
	}
	// Q-bit is bit 4
	qBit := (altCode >> 4) & 1
	if qBit == 1 {
		n := ((altCode & 0xFE0) >> 1) | (altCode & 0x0F)
		altFt := float64(n)*25 - 1000
		return altFt * 0.3048
	}
	return -9999 // Gray-coded, skip
}

// cprMod returns the positive modulo of x with respect to y (always >= 0).
func cprMod(x, y float64) float64 {
	result := math.Mod(x, y)
	if result < 0 {
		result += y
	}
	return result
}

// decodeCPRLocal decodes a single CPR frame using a reference position.
func decodeCPRLocal(cprLat, cprLon, cprF int, refLat, refLon float64) (float64, float64, bool) {
	const cprMax = 131072.0

	NZ := 60.0
	dLat := 360.0 / (4*NZ - float64(cprF))

	cprLatF := float64(cprLat) / cprMax
	j := math.Floor(refLat/dLat) + math.Floor(0.5+cprMod(refLat, dLat)/dLat-cprLatF)
	lat := dLat * (j + cprLatF)

	if lat < -90 || lat > 90 {
		return 0, 0, false
	}

	nl := cprNL(lat)
	ni := math.Max(nl-float64(cprF), 1)
	dLon := 360.0 / ni

	cprLonF := float64(cprLon) / cprMax
	m := math.Floor(refLon/dLon) + math.Floor(0.5+cprMod(refLon, dLon)/dLon-cprLonF)
	lon := dLon * (m + cprLonF)

	if lon > 180 {
		lon -= 360
	}
	if lon < -180 {
		lon += 360
	}

	return lat, lon, true
}

func cprNL(lat float64) float64 {
	if lat < 0 {
		lat = -lat
	}
	if lat >= 87 {
		return 1
	}
	nzAngle := math.Pi / (2 * 15)
	return math.Floor(2 * math.Pi / math.Acos(1-(1-math.Cos(nzAngle))/math.Pow(math.Cos(math.Pi*lat/180), 2)))
}
