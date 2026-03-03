package mlat

import (
	"math"
	"testing"
)

// TestECEFRoundTrip verifies lat/lon/alt -> ECEF -> lat/lon/alt is identity
func TestECEFRoundTrip(t *testing.T) {
	tests := []struct {
		lat, lon, alt float64
	}{
		{50.0, -5.5, 100.0},
		{0.0, 0.0, 0.0},
		{-33.8688, 151.2093, 50.0},
		{90.0, 0.0, 0.0},
	}

	for _, tc := range tests {
		x, y, z := LatLonAltToECEF(tc.lat, tc.lon, tc.alt)
		lat, lon, alt := ECEFToLatLonAlt(x, y, z)

		if math.Abs(lat-tc.lat) > 1e-6 {
			t.Errorf("lat: got %.8f, want %.8f", lat, tc.lat)
		}
		if math.Abs(lon-tc.lon) > 1e-6 {
			t.Errorf("lon: got %.8f, want %.8f", lon, tc.lon)
		}
		if math.Abs(alt-tc.alt) > 1.0 {
			t.Errorf("alt: got %.2f, want %.2f", alt, tc.alt)
		}
	}
}

// TestMLATWithSyntheticData creates a known aircraft position,
// computes synthetic TDOA timestamps, and verifies the solver recovers it.
func TestMLATWithSyntheticData(t *testing.T) {
	// Known aircraft position (over Cornwall, UK, at ~10km altitude)
	aircraftLat := 50.05
	aircraftLon := -5.90
	aircraftAlt := 10000.0

	ax, ay, az := LatLonAltToECEF(aircraftLat, aircraftLon, aircraftAlt)

	// Sensor positions (matching the real 4DSky network)
	sensors := []struct {
		id       int64
		lat, lon float64
		alt      float64
	}{
		{1, 50.102509, -5.68199, 192.8},
		{2, 49.95967, -6.28422, 67.0},
		{3, 49.94661, -6.33147, 52.4},
		{4, 49.89252, -6.34473, 74.7},
		{5, 49.91428, -6.29487, 91.4},
	}

	// Compute true ranges and synthetic timestamps
	ranges := make([]float64, len(sensors))
	for i, s := range sensors {
		sx, sy, sz := LatLonAltToECEF(s.lat, s.lon, s.alt)
		dx := ax - sx
		dy := ay - sy
		dz := az - sz
		ranges[i] = math.Sqrt(dx*dx + dy*dy + dz*dz)
	}

	// Timestamps: reference sensor receives signal at t=0, others offset by TDOA
	baseTime := uint64(43200_000_000_000) // noon in nanoseconds
	readings := make([]SensorReading, len(sensors))
	for i, s := range sensors {
		tdoaSeconds := (ranges[i] - ranges[0]) / speedOfLight
		tdoaNs := uint64(tdoaSeconds * 1e9)

		readings[i] = SensorReading{
			SensorID:  s.id,
			Latitude:  s.lat,
			Longitude: s.lon,
			Altitude:  s.alt,
			Timestamp: baseTime + tdoaNs,
			ICAOAddr:  "abc123",
		}
	}

	pos, err := CalculatePosition(readings)
	if err != nil {
		t.Fatalf("CalculatePosition failed: %v", err)
	}
	if pos == nil {
		t.Fatal("CalculatePosition returned nil")
	}

	// Check accuracy (should be within a few km for this geometry)
	latErr := math.Abs(pos.Latitude - aircraftLat)
	lonErr := math.Abs(pos.Longitude - aircraftLon)

	t.Logf("True:     lat=%.6f lon=%.6f alt=%.0f", aircraftLat, aircraftLon, aircraftAlt)
	t.Logf("Computed: lat=%.6f lon=%.6f alt=%.0f", pos.Latitude, pos.Longitude, pos.Altitude)
	t.Logf("Error:    lat=%.6f deg lon=%.6f deg", latErr, lonErr)
	t.Logf("GDOP=%.2f Residual=%.1fm", pos.GDOP, pos.Residual)

	// With perfect synthetic data we should get very close
	if latErr > 0.1 {
		t.Errorf("latitude error too large: %.6f degrees", latErr)
	}
	if lonErr > 0.1 {
		t.Errorf("longitude error too large: %.6f degrees", lonErr)
	}
}

// TestExtractICAO tests ICAO extraction from Mode-S messages
func TestExtractICAO(t *testing.T) {
	// DF17 message (first byte = 0x8D = 10001 101, DF = 10001 = 17)
	df17 := []byte{0x8D, 0x40, 0x62, 0x1D, 0x58, 0xC3, 0x82, 0xD6, 0x90, 0xC8, 0xAC, 0x28, 0x63, 0xA7}
	icao := ExtractICAO(df17)
	if icao != "40621d" {
		t.Errorf("DF17 ICAO: got %s, want 40621d", icao)
	}

	// DF11 message (first byte = 0x5D = 01011 101, DF = 01011 = 11)
	df11 := []byte{0x5D, 0xAB, 0xCD, 0xEF, 0x00, 0x00, 0x00}
	icao = ExtractICAO(df11)
	if icao != "abcdef" {
		t.Errorf("DF11 ICAO: got %s, want abcdef", icao)
	}

	// Too short
	icao = ExtractICAO([]byte{0x8D, 0x40})
	if icao != "" {
		t.Errorf("short message should return empty, got %s", icao)
	}

	// DF4 (should return empty since we don't handle it without CRC)
	df4 := []byte{0x20, 0x40, 0x62, 0x1D, 0x58, 0xC3, 0x82}
	icao = ExtractICAO(df4)
	if icao != "" {
		t.Errorf("DF4 should return empty, got %s", icao)
	}
}

func TestSolve3x3(t *testing.T) {
	// Simple test: identity matrix
	A := [][]float64{
		{1, 0, 0},
		{0, 1, 0},
		{0, 0, 1},
	}
	b := []float64{3, 5, 7}
	x, err := solve3x3(A, b)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range x {
		if math.Abs(v-b[i]) > 1e-10 {
			t.Errorf("x[%d] = %f, want %f", i, v, b[i])
		}
	}

	// Singular matrix should error
	S := [][]float64{
		{1, 2, 3},
		{2, 4, 6},
		{1, 1, 1},
	}
	_, err = solve3x3(S, []float64{1, 2, 3})
	if err == nil {
		t.Error("expected error for singular matrix")
	}
}
