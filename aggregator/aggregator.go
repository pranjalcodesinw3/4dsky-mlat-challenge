package aggregator

import (
	"sort"
	"sync"
	"time"

	"quickstart/mlat"
)

// Aggregator collects sensor readings and groups them by aircraft ICAO address,
// ensuring time-correlated observations are used for MLAT.
type Aggregator struct {
	mu       sync.RWMutex
	readings map[string][]mlat.SensorReading // key: ICAO address
	maxAge   time.Duration
	window   time.Duration // max time window for correlated readings
}

// New creates a new Aggregator.
// maxAge: how long to keep readings before cleanup.
// The correlation window is set to 200ms (signal traversal ~60km baseline < 1ms,
// but clock sync uncertainties between distributed receivers can be larger).
func New(maxAge time.Duration) *Aggregator {
	return &Aggregator{
		readings: make(map[string][]mlat.SensorReading),
		maxAge:   maxAge,
		window:   200 * time.Millisecond,
	}
}

// Add adds a sensor reading to the aggregator
func (a *Aggregator) Add(reading mlat.SensorReading) {
	a.mu.Lock()
	defer a.mu.Unlock()

	icao := reading.ICAOAddr
	if icao == "" {
		return
	}

	a.readings[icao] = append(a.readings[icao], reading)
}

// GetReadyForMLAT returns aircraft ICAOs that have 4+ readings from different sensors
func (a *Aggregator) GetReadyForMLAT() []string {
	a.mu.RLock()
	defer a.mu.RUnlock()

	var ready []string
	for icao, readings := range a.readings {
		// Find best cluster of time-correlated readings from distinct sensors
		cluster := a.bestCluster(readings)
		sensors := make(map[int64]bool)
		for _, r := range cluster {
			sensors[r.SensorID] = true
		}
		if len(sensors) >= 4 {
			ready = append(ready, icao)
		}
	}
	return ready
}

// bestCluster finds the largest group of readings within the correlation window
// from distinct sensors. Sliding window approach.
func (a *Aggregator) bestCluster(readings []mlat.SensorReading) []mlat.SensorReading {
	if len(readings) < 4 {
		return readings
	}

	// Sort by timestamp
	sorted := make([]mlat.SensorReading, len(readings))
	copy(sorted, readings)
	sort.Slice(sorted, func(i, j int) bool {
		return sorted[i].Timestamp < sorted[j].Timestamp
	})

	windowNs := uint64(a.window.Nanoseconds())
	bestStart := 0
	bestEnd := 0
	bestSensorCount := 0

	for start := 0; start < len(sorted); start++ {
		end := start
		sensors := make(map[int64]bool)
		for end < len(sorted) && sorted[end].Timestamp-sorted[start].Timestamp <= windowNs {
			sensors[sorted[end].SensorID] = true
			end++
		}
		if len(sensors) > bestSensorCount {
			bestSensorCount = len(sensors)
			bestStart = start
			bestEnd = end
		}
	}

	return sorted[bestStart:bestEnd]
}

// GetReadingsForMLAT returns time-correlated readings from distinct sensors.
// Picks one reading per sensor (closest to median timestamp) from the best cluster.
func (a *Aggregator) GetReadingsForMLAT(icao string) []mlat.SensorReading {
	a.mu.Lock()
	defer a.mu.Unlock()

	allReadings := a.readings[icao]
	cluster := a.bestCluster(allReadings)

	// Keep one reading per sensor (most recent within the cluster)
	sensorReadings := make(map[int64]mlat.SensorReading)
	for _, r := range cluster {
		existing, exists := sensorReadings[r.SensorID]
		if !exists || r.Timestamp > existing.Timestamp {
			sensorReadings[r.SensorID] = r
		}
	}

	var result []mlat.SensorReading
	for _, r := range sensorReadings {
		result = append(result, r)
	}

	// Consume these readings
	delete(a.readings, icao)
	return result
}

// Cleanup removes old readings to prevent memory growth.
// Keeps only the most recent readings per ICAO.
func (a *Aggregator) Cleanup() {
	a.mu.Lock()
	defer a.mu.Unlock()

	for icao, readings := range a.readings {
		if len(readings) > 200 {
			// Keep last 100
			a.readings[icao] = readings[len(readings)-100:]
		}
	}
}

// Stats returns current aggregator statistics
func (a *Aggregator) Stats() (aircraftCount int, totalReadings int) {
	a.mu.RLock()
	defer a.mu.RUnlock()

	aircraftCount = len(a.readings)
	for _, readings := range a.readings {
		totalReadings += len(readings)
	}
	return
}
