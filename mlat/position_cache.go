package mlat

import (
	"fmt"
	"math"
	"sort"
	"sync"
	"time"
)

const (
	maxCacheAge  = 120 * time.Second
	maxCacheSize = 5000

	// maxSpeedMS is the physical speed ceiling (Mach ~3 / ~1030 m/s)
	maxSpeedMS = 1030.0

	// outlierThresholdM is the per-sensor TOA residual ceiling in meters
	outlierThresholdM = 3000.0

	// minSensorsAfterRejection is the floor below which we stop removing sensors
	minSensorsAfterRejection = 3
)

// CachedPosition holds the most recent solved position for one ICAO address,
// plus a velocity vector that allows short-term linear extrapolation.
type CachedPosition struct {
	ECEF        [3]float64 // X, Y, Z in metres (ECEF)
	Velocity    [3]float64 // Vx, Vy, Vz in m/s
	Timestamp   time.Time
	Residual    float64
	GDOP        float64
	UpdateCount int
}

// PositionCache is a thread-safe, per-ICAO store of recent solved positions.
type PositionCache struct {
	mu      sync.RWMutex
	entries map[string]*CachedPosition
}

// NewPositionCache creates a ready-to-use PositionCache.
func NewPositionCache() *PositionCache {
	return &PositionCache{
		entries: make(map[string]*CachedPosition),
	}
}

// Update stores a new solved position for the given ICAO.
// If a previous position exists and the inter-fix interval is < 60 s, the
// instantaneous velocity is computed and stored for later prediction.
func (pc *PositionCache) Update(icao string, pos *Position, timestamp time.Time) {
	ecefX, ecefY, ecefZ := LatLonAltToECEF(pos.Latitude, pos.Longitude, pos.Altitude)

	pc.mu.Lock()
	defer pc.mu.Unlock()

	prev, exists := pc.entries[icao]

	entry := &CachedPosition{
		ECEF:      [3]float64{ecefX, ecefY, ecefZ},
		Timestamp: timestamp,
		Residual:  pos.Residual,
		GDOP:      pos.GDOP,
	}

	if exists {
		entry.UpdateCount = prev.UpdateCount + 1
		dt := timestamp.Sub(prev.Timestamp).Seconds()
		if dt > 0 && dt < 60.0 {
			entry.Velocity = [3]float64{
				(ecefX - prev.ECEF[0]) / dt,
				(ecefY - prev.ECEF[1]) / dt,
				(ecefZ - prev.ECEF[2]) / dt,
			}
		} else {
			// Keep any previously injected velocity rather than zeroing it.
			entry.Velocity = prev.Velocity
		}
	}

	pc.entries[icao] = entry
	pc.maybeEvict()
}

// Predict returns a linearly-extrapolated ECEF position for the given ICAO at
// targetTime.  Returns ok=false if no entry exists, the entry is stale, or the
// extrapolation window exceeds 60 s.
func (pc *PositionCache) Predict(icao string, targetTime time.Time) (ecef [3]float64, ok bool) {
	pc.mu.RLock()
	entry, exists := pc.entries[icao]
	pc.mu.RUnlock()

	if !exists {
		return ecef, false
	}
	if time.Since(entry.Timestamp) > maxCacheAge {
		return ecef, false
	}
	dt := targetTime.Sub(entry.Timestamp).Seconds()
	if dt <= 0 || dt > 60.0 {
		return ecef, false
	}

	ecef = [3]float64{
		entry.ECEF[0] + entry.Velocity[0]*dt,
		entry.ECEF[1] + entry.Velocity[1]*dt,
		entry.ECEF[2] + entry.Velocity[2]*dt,
	}
	return ecef, true
}

// IsPhysicallyConsistent returns true when the implied speed from the cached
// position to newPos is below the Mach-3 ceiling (1030 m/s).
// Always returns true when there is no cached entry for the ICAO.
func (pc *PositionCache) IsPhysicallyConsistent(icao string, newPos *Position) bool {
	pc.mu.RLock()
	entry, exists := pc.entries[icao]
	pc.mu.RUnlock()

	if !exists {
		return true
	}
	dt := time.Since(entry.Timestamp).Seconds()
	if dt <= 0 {
		return true
	}

	nx, ny, nz := LatLonAltToECEF(newPos.Latitude, newPos.Longitude, newPos.Altitude)
	dx := nx - entry.ECEF[0]
	dy := ny - entry.ECEF[1]
	dz := nz - entry.ECEF[2]
	dist := math.Sqrt(dx*dx + dy*dy + dz*dz)
	speed := dist / dt

	return speed < maxSpeedMS
}

// InjectADSBVelocity updates the velocity for an ICAO from an ADS-B TC19
// (airborne velocity) decode.  It is a no-op when no position has been cached
// yet for this ICAO.
func (pc *PositionCache) InjectADSBVelocity(icao string, vx, vy, vz float64) {
	pc.mu.Lock()
	defer pc.mu.Unlock()

	entry, exists := pc.entries[icao]
	if !exists {
		return
	}
	entry.Velocity = [3]float64{vx, vy, vz}
}

// Purge removes all entries older than maxCacheAge.
func (pc *PositionCache) Purge() {
	pc.mu.Lock()
	defer pc.mu.Unlock()

	now := time.Now()
	for icao, e := range pc.entries {
		if now.Sub(e.Timestamp) > maxCacheAge {
			delete(pc.entries, icao)
		}
	}
}

// maybeEvict is called with the write lock already held.
// When the cache exceeds maxCacheSize it prunes the oldest half.
func (pc *PositionCache) maybeEvict() {
	if len(pc.entries) <= maxCacheSize {
		return
	}

	type kv struct {
		icao string
		ts   time.Time
	}
	all := make([]kv, 0, len(pc.entries))
	for icao, e := range pc.entries {
		all = append(all, kv{icao, e.Timestamp})
	}
	sort.Slice(all, func(i, j int) bool {
		return all[i].ts.Before(all[j].ts)
	})
	// Remove the oldest half.
	pruneCount := len(all) / 2
	for i := 0; i < pruneCount; i++ {
		delete(pc.entries, all[i].icao)
	}
}

// ---------------------------------------------------------------------------
// Outlier rejection
// ---------------------------------------------------------------------------

// sensorTOAResidual returns the per-sensor TOA residual in metres for the
// given solved position.
//
//	residual_i = |t_i - t0_hat - d_i/c| * c
//
// where t0_hat = mean(t_j - d_j/c).
func sensorTOAResiduals(readings []SensorReading, pos *Position) []float64 {
	n := len(readings)
	sx, sy, sz := sensorsToECEF(readings)
	ex, ey, ez := LatLonAltToECEF(pos.Latitude, pos.Longitude, pos.Altitude)

	d := make([]float64, n)
	t := make([]float64, n)
	for i := range readings {
		dx := ex - sx[i]
		dy := ey - sy[i]
		dz := ez - sz[i]
		d[i] = math.Sqrt(dx*dx + dy*dy + dz*dz)
		t[i] = float64(readings[i].Timestamp) * 1e-9 // nanoseconds -> seconds
	}

	// Compute t0_hat = mean(t_i - d_i/c)
	var t0Sum float64
	for i := 0; i < n; i++ {
		t0Sum += t[i] - d[i]/speedOfLight
	}
	t0Hat := t0Sum / float64(n)

	residuals := make([]float64, n)
	for i := 0; i < n; i++ {
		residuals[i] = math.Abs(t[i]-t0Hat-d[i]/speedOfLight) * speedOfLight
	}
	return residuals
}

// RejectOutliers removes the single worst-residual sensor from readings if its
// TOA residual exceeds outlierThresholdM (3000 m).  At least
// minSensorsAfterRejection sensors are always retained.  The caller should
// iterate (solve -> reject -> re-solve -> reject …) until this function
// returns the slice unchanged.
func RejectOutliers(readings []SensorReading, pos *Position) []SensorReading {
	n := len(readings)
	if n <= minSensorsAfterRejection {
		return readings
	}

	residuals := sensorTOAResiduals(readings, pos)

	// Find the worst sensor.
	worstIdx := 0
	worstResidual := residuals[0]
	for i := 1; i < n; i++ {
		if residuals[i] > worstResidual {
			worstResidual = residuals[i]
			worstIdx = i
		}
	}

	if worstResidual <= outlierThresholdM {
		return readings // no outlier above threshold
	}

	// Removing the worst sensor must leave at least minSensorsAfterRejection.
	if n-1 < minSensorsAfterRejection {
		return readings
	}

	cleaned := make([]SensorReading, 0, n-1)
	for i, r := range readings {
		if i != worstIdx {
			cleaned = append(cleaned, r)
		}
	}
	return cleaned
}

// SolveWithOutlierRejection iteratively solves the MLAT problem using
// CalculatePositionFrischTOA, removes the worst outlier sensor after each
// solve, and repeats until no sensor exceeds the residual threshold or the
// sensor floor (3) is reached.  It returns the best (lowest-residual) valid
// solution found during the loop.
func SolveWithOutlierRejection(readings []SensorReading) (*Position, error) {
	if len(readings) < minSensorsAfterRejection {
		return nil, fmt.Errorf("not enough sensors: %d", len(readings))
	}

	current := make([]SensorReading, len(readings))
	copy(current, readings)

	var best *Position

	for {
		if len(current) < minSensorsAfterRejection {
			break
		}

		// Need at least 4 for CalculatePositionFrischTOA.
		if len(current) < 4 {
			break
		}

		pos, err := CalculatePositionFrischTOA(current)
		if err != nil || pos == nil {
			// Solver failed; drop the last sensor and retry if floor not hit.
			if len(current)-1 < minSensorsAfterRejection {
				break
			}
			current = current[:len(current)-1]
			continue
		}

		// Track best solution (lowest residual).
		if best == nil || pos.Residual < best.Residual {
			best = pos
		}

		// Attempt outlier removal.
		pruned := RejectOutliers(current, pos)
		if len(pruned) == len(current) {
			// No outlier found; we are done.
			break
		}
		current = pruned
	}

	if best == nil {
		return nil, fmt.Errorf("solver failed for all sensor subsets")
	}
	return best, nil
}
