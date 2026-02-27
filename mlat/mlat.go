package mlat

import (
	"math"
)

// Position represents a calculated aircraft position
type Position struct {
	Latitude  float64
	Longitude float64
	Altitude  float64
}

// SensorReading represents a single sensor's reception of an aircraft signal
type SensorReading struct {
	SensorID   int64
	Latitude   float64
	Longitude  float64
	Altitude   float64
	Timestamp  uint64 // nanoseconds since midnight
	ModeS      []byte
	ICAOAddr   string
}

// Constants for WGS84 ellipsoid
const (
	earthRadiusM = 6371000.0 // meters
	speedOfLight = 299792458.0 // m/s
)

// CalculatePosition performs multilateration given 4+ sensor readings
// Returns the estimated aircraft position
func CalculatePosition(readings []SensorReading) (*Position, error) {
	if len(readings) < 4 {
		return nil, nil
	}

	// Use the first sensor as reference
	ref := readings[0]
	refX, refY, refZ := latLonAltToECEF(ref.Latitude, ref.Longitude, ref.Altitude)

	// Simple iterative solver: start with centroid of sensors, refine
	var sumLat, sumLon float64
	for _, r := range readings {
		sumLat += r.Latitude
		sumLon += r.Longitude
	}

	// Initial estimate: centroid of sensors (aircraft likely nearby)
	estLat := sumLat / float64(len(readings))
	estLon := sumLon / float64(len(readings))
	estAlt := 10000.0 // Assume ~10km altitude initially

	// Iterative least-squares refinement
	for iter := 0; iter < 20; iter++ {
		estX, estY, estZ := latLonAltToECEF(estLat, estLon, estAlt)

		// Calculate expected ranges from estimated position to each sensor
		var gradLat, gradLon float64
		var totalError float64

		for i, r := range readings {
			sX, sY, sZ := latLonAltToECEF(r.Latitude, r.Longitude, r.Altitude)

			// Distance from estimated position to this sensor
			dist := math.Sqrt((estX-sX)*(estX-sX) + (estY-sY)*(estY-sY) + (estZ-sZ)*(estZ-sZ))

			// TDOA relative to reference sensor
			if i > 0 {
				refSX, refSY, refSZ := latLonAltToECEF(readings[0].Latitude, readings[0].Longitude, readings[0].Altitude)
				refDist := math.Sqrt((estX-refSX)*(estX-refSX) + (estY-refSY)*(estY-refSY) + (estZ-refSZ)*(estZ-refSZ))

				expectedTDOA := ((dist - refDist) / speedOfLight) * 1e9
				actualTDOA := float64(r.Timestamp - readings[0].Timestamp)

				err := expectedTDOA - actualTDOA
				totalError += err * err

				// Gradient descent step
				step := 0.00001 * err
				gradLat += step * (r.Latitude - estLat)
				gradLon += step * (r.Longitude - estLon)
			}
		}

		// Update estimate
		estLat += gradLat
		estLon += gradLon

		// Convergence check
		if totalError < 1e-6 {
			break
		}

		// Suppress unused variable warnings
		_ = refX
		_ = refY
		_ = refZ
	}

	return &Position{
		Latitude:  estLat,
		Longitude: estLon,
		Altitude:  estAlt,
	}, nil
}

// latLonAltToECEF converts geodetic coordinates to Earth-Centered Earth-Fixed
func latLonAltToECEF(lat, lon, alt float64) (x, y, z float64) {
	latRad := lat * math.Pi / 180.0
	lonRad := lon * math.Pi / 180.0

	// WGS84 parameters
	a := 6378137.0          // semi-major axis
	f := 1.0 / 298.257223563 // flattening
	e2 := 2*f - f*f          // eccentricity squared

	sinLat := math.Sin(latRad)
	cosLat := math.Cos(latRad)
	sinLon := math.Sin(lonRad)
	cosLon := math.Cos(lonRad)

	N := a / math.Sqrt(1-e2*sinLat*sinLat)

	x = (N + alt) * cosLat * cosLon
	y = (N + alt) * cosLat * sinLon
	z = (N*(1-e2) + alt) * sinLat

	return x, y, z
}
