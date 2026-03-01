package aggregator

import (
	"sync"
	"time"

	"quickstart/mlat"
)

// Aggregator collects sensor readings and groups them by aircraft ICAO address
type Aggregator struct {
	mu       sync.RWMutex
	readings map[string][]mlat.SensorReading // key: ICAO address
	maxAge   time.Duration
}

// New creates a new Aggregator
func New(maxAge time.Duration) *Aggregator {
	return &Aggregator{
		readings: make(map[string][]mlat.SensorReading),
		maxAge:   maxAge,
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
		sensors := make(map[int64]bool)
		for _, r := range readings {
			sensors[r.SensorID] = true
		}
		if len(sensors) >= 4 {
			ready = append(ready, icao)
		}
	}
	return ready
}

// GetReadingsForMLAT returns readings grouped by unique sensors (one per sensor, most recent)
func (a *Aggregator) GetReadingsForMLAT(icao string) []mlat.SensorReading {
	a.mu.Lock()
	defer a.mu.Unlock()

	allReadings := a.readings[icao]

	// Keep only the most recent reading per sensor
	sensorReadings := make(map[int64]mlat.SensorReading)
	for _, r := range allReadings {
		existing, exists := sensorReadings[r.SensorID]
		if !exists || r.Timestamp > existing.Timestamp {
			sensorReadings[r.SensorID] = r
		}
	}

	var result []mlat.SensorReading
	for _, r := range sensorReadings {
		result = append(result, r)
	}

	delete(a.readings, icao)
	return result
}

// Cleanup removes old readings to prevent memory growth
func (a *Aggregator) Cleanup() {
	a.mu.Lock()
	defer a.mu.Unlock()

	for icao, readings := range a.readings {
		if len(readings) > 100 {
			a.readings[icao] = readings[len(readings)-50:]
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
