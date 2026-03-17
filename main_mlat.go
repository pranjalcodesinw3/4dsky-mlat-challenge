// main_mlat.go
// MLAT-enabled ADS-B buyer that calculates aircraft positions from multiple sensors
// using Time Difference of Arrival (TDOA) multilateration.
//
// Features:
//   - Gauss-Newton TDOA solver with altitude regularization
//   - Best-subset selection (tries all C(n,4) sensor combinations)
//   - ADS-B position extraction for validation and solver hints
//   - Velocity constraint to reject physically impossible solutions
//   - GDOP pre-screening to skip hopeless geometry
//
// Usage:
//   go run main_mlat.go --port=61336 --mode=peer --buyer-or-seller=buyer --list-of-sellers-source=env --envFile=.buyer-env

package main

import (
	"context"
	"encoding/binary"
	"fmt"
	"io"
	"log"
	"math"
	"os"
	"sync"
	"time"

	"quickstart/aggregator"
	"quickstart/mlat"

	neuronsdk "github.com/NeuronInnovations/neuron-go-hedera-sdk"
	commonlib "github.com/NeuronInnovations/neuron-go-hedera-sdk/common-lib"
	keylib "github.com/NeuronInnovations/neuron-go-hedera-sdk/keylib"

	"github.com/hashgraph/hedera-sdk-go/v2"
	"github.com/libp2p/go-libp2p/core/host"
	"github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
	"github.com/libp2p/go-libp2p/core/protocol"
)

const (
	sensorIDSize             = 8
	sensorLongitudeSize      = 8
	sensorLatitudeSize       = 8
	sensorAltitudeSize       = 8
	secondsSinceMidnightSize = 8
	nanosecondsSize          = 8
	minFixedSize             = sensorIDSize + sensorLatitudeSize + sensorLongitudeSize + sensorAltitudeSize + secondsSinceMidnightSize + nanosecondsSize

	// Reference position for CPR decoding (Cornwall/Scilly Isles area)
	cornwallRefLat = 50.05
	cornwallRefLon = -6.00

	// Max plausible aircraft speed (Mach 1.8, well above any civilian aircraft)
	maxSpeedMps = 600.0
)

// SensorLocation represents a known sensor position
type SensorLocation struct {
	Lat float64
	Lon float64
	Alt float64
}

// Known sensor locations from 4DSky network (Cornwall/Scilly Isles, UK)
var locationOverridesData = []struct {
	PubKey string
	Loc    SensorLocation
}{
	{"027c4a53123b00b54cd004c684a6f93e02fc423d080dc065c2d2efa9b94b660826", SensorLocation{50.102509, -5.68199, 192.8}},
	{"0237ec14e56be526c011c6e6f3c23afead31fceabe2302822985a3c187fc6b72b8", SensorLocation{49.95967, -6.28422, 67.0}},
	{"025d2f109933ce63bb998bc3cf41549e1557fcd1937c5349a9f6f586226ad72fc3", SensorLocation{49.94661, -6.33147, 52.4}},
	{"02e2b54578b8861b5e57aee78bd2452a00d73d30d7706b35856af8b5d56f74d1df", SensorLocation{49.89252, -6.34473, 74.7}},
	{"0359507a76239e5b7db5bd20b900225d72cdc6be4e11599e3e0b97c5c815a75d1a", SensorLocation{49.91428, -6.29487, 91.4}},
	{"02388bdffad38859b6892baaa511a174fcb1dd84f3cb74cc8feb088e004ce5ddf4", SensorLocation{50.10246, -5.66815, 185.8}},
	{"03f34b08f08471eb8049739d2e9c7fa09326e871a648d0b067bc5f517046dd4f15", SensorLocation{50.15498, -5.65337, 180.8}},
	{"021a29e755951b0f0267c0357e8d01489ae41abbe54818e4975b33ca5553b7a902", SensorLocation{50.09917, -5.55674, 146.4}},
	{"022b58a706abfd29d12011f7e08ad037aac80a9c3651ccd5d44679cfb6bfcd409a", SensorLocation{50.20571, -5.49855, 149.4}},
}

func initLocationOverrides() map[peer.ID]SensorLocation {
	overrides := make(map[peer.ID]SensorLocation)
	for _, data := range locationOverridesData {
		peerIDStr := keylib.ConvertHederaPublicKeyToPeerID(data.PubKey)
		peerID, err := peer.Decode(peerIDStr)
		if err != nil {
			log.Printf("[INIT] Warning: failed to decode peer ID for key %s: %v", data.PubKey[:16], err)
			continue
		}
		overrides[peerID] = data.Loc
	}
	return overrides
}

// AircraftHistory tracks recent positions for velocity validation and ADS-B benchmarking
type AircraftHistory struct {
	Position *mlat.Position
	Time     time.Time
	ADSBPos  *mlat.ADSBPosition
	ADSBTime time.Time
}

// Global aggregator, track manager, clock calibrator, position cache, HCS publisher, and web server
var (
	globalAggregator *aggregator.Aggregator
	aggregatorOnce   sync.Once
	trackManager     *mlat.TrackManager
	clockCal         *mlat.ClockCalibrator
	posCache         *mlat.PositionCache
	hcsPublisher     *mlat.HCSPublisher
	webServer        *mlat.WebServer
)

func getAggregator() *aggregator.Aggregator {
	aggregatorOnce.Do(func() {
		globalAggregator = aggregator.New(10 * time.Second)
	})
	return globalAggregator
}

// Statistics
type stats struct {
	mu              sync.Mutex
	totalMessages   uint64
	mlatAttempts    uint64
	mlatSuccesses   uint64
	adsbPositions   uint64
	mlatRejVelocity uint64
	history         map[string]*AircraftHistory
}

var globalStats = &stats{
	history: make(map[string]*AircraftHistory),
}

func readExact(s network.Stream, buf []byte) error {
	var total int
	for total < len(buf) {
		n, err := s.Read(buf[total:])
		if err != nil {
			return err
		}
		if n == 0 {
			return io.EOF
		}
		total += n
	}
	return nil
}

func float64FromByte(bytes []byte) float64 {
	bits := binary.BigEndian.Uint64(bytes)
	return math.Float64frombits(bits)
}

func int64FromByte(bytes []byte) int64 {
	return int64(binary.BigEndian.Uint64(bytes))
}

func uint64FromByte(bytes []byte) uint64 {
	return binary.BigEndian.Uint64(bytes)
}

// haversineDistMeters returns approximate (dx, dy) displacement in meters
func haversineDistMeters(lat1, lon1, lat2, lon2 float64) (float64, float64) {
	const earthR = 6371000.0
	dlat := (lat2 - lat1) * math.Pi / 180
	dlon := (lon2 - lon1) * math.Pi / 180
	avgLat := (lat1 + lat2) / 2 * math.Pi / 180
	dy := dlat * earthR
	dx := dlon * earthR * math.Cos(avgLat)
	return dx, dy
}

// mlatProcessor runs in background, periodically checking for MLAT-ready aircraft
func mlatProcessor(ctx context.Context) {
	ticker := time.NewTicker(100 * time.Millisecond)
	defer ticker.Stop()

	statsTicker := time.NewTicker(10 * time.Second)
	defer statsTicker.Stop()

	agg := getAggregator()

	for {
		select {
		case <-ctx.Done():
			return
		case <-statsTicker.C:
			aircraft, readings := agg.Stats()
			globalStats.mu.Lock()
			log.Printf("[STATS] Aircraft: %d | Buf: %d | Attempts: %d | Success: %d | ADS-B: %d | VelReject: %d | Tracking: %d",
				aircraft, readings, globalStats.mlatAttempts, globalStats.mlatSuccesses,
				globalStats.adsbPositions, globalStats.mlatRejVelocity, len(globalStats.history))
			globalStats.mu.Unlock()
			agg.Cleanup()
			trackManager.Prune(time.Now())
		case <-ticker.C:
			readyICAOs := agg.GetReadyForMLAT()

			for _, icao := range readyICAOs {
				readings := agg.GetReadingsForMLAT(icao)
				if len(readings) < 3 {
					continue
				}

				// Apply clock corrections before solving
				readings = clockCal.NormalizeTimestamps(readings)

				globalStats.mu.Lock()
				globalStats.mlatAttempts++
				hist := globalStats.history[icao]

				// Try with ADS-B hint first if available (requires 4+ sensors)
				var pos *mlat.Position
				var err error
				if len(readings) >= 4 && hist != nil && hist.ADSBPos != nil && time.Since(hist.ADSBTime) < 10*time.Second {
					pos, err = mlat.CalculatePositionWithHint(readings,
						hist.ADSBPos.Latitude, hist.ADSBPos.Longitude, hist.ADSBPos.Altitude)
				}
				globalStats.mu.Unlock()

				// Fallback: outlier rejection + best-subset (requires 4+ sensors)
				if pos == nil && len(readings) >= 4 {
					pos, err = mlat.SolveWithOutlierRejection(readings)
				}
				if pos == nil && len(readings) >= 4 {
					pos, err = mlat.CalculateBestPosition(readings)
				}

				// 3-sensor + altitude solve: when exactly 3 sensors and we have a known altitude
				if pos == nil && len(readings) == 3 {
					globalStats.mu.Lock()
					h3 := globalStats.history[icao]
					var knownAlt float64
					hasAlt := false
					if h3 != nil && h3.ADSBPos != nil && h3.ADSBPos.HasAlt && time.Since(h3.ADSBTime) < 30*time.Second {
						knownAlt = h3.ADSBPos.Altitude
						hasAlt = true
					}
					globalStats.mu.Unlock()
					if hasAlt {
						pos, err = mlat.CalculatePosition3SensorAlt(readings, knownAlt)
					}
				}

				if err != nil {
					log.Printf("[MLAT] %s: %v (sensors=%d)", icao, err, len(readings))
					continue
				}
				if pos == nil {
					continue
				}

				now := time.Now()

				// Physical consistency check via position cache
				if !posCache.IsPhysicallyConsistent(icao, pos) {
					continue
				}

				globalStats.mu.Lock()

				// Velocity check: reject physically impossible movement
				if hist != nil && hist.Position != nil {
					dt := now.Sub(hist.Time).Seconds()
					if dt > 0 && dt < 30 {
						dx, dy := haversineDistMeters(
							hist.Position.Latitude, hist.Position.Longitude,
							pos.Latitude, pos.Longitude)
						dAlt := pos.Altitude - hist.Position.Altitude
						dist3d := math.Sqrt(dx*dx + dy*dy + dAlt*dAlt)
						speed := dist3d / dt
						if speed > maxSpeedMps {
							globalStats.mlatRejVelocity++
							globalStats.mu.Unlock()
							continue
						}
					}
				}

				globalStats.mlatSuccesses++

				// Attest the fix to Hedera Consensus Service asynchronously
				if hcsPublisher != nil {
					hcsPublisher.PublishFix(icao, pos, len(readings))
				}

				// ADS-B validation: compute error vs last known GPS fix
				adsbNote := ""
				if hist != nil && hist.ADSBPos != nil && time.Since(hist.ADSBTime) < 5*time.Second {
					dx, dy := haversineDistMeters(
						hist.ADSBPos.Latitude, hist.ADSBPos.Longitude,
						pos.Latitude, pos.Longitude)
					errM := math.Sqrt(dx*dx + dy*dy)
					adsbNote = fmt.Sprintf("  ADS-B err: %.0f m (GPS: %.6f, %.6f, %.0fm)\n",
						errM, hist.ADSBPos.Latitude, hist.ADSBPos.Longitude, hist.ADSBPos.Altitude)
				}

				if globalStats.history[icao] == nil {
					globalStats.history[icao] = &AircraftHistory{}
				}
				globalStats.history[icao].Position = pos
				globalStats.history[icao].Time = now
				globalStats.mu.Unlock()

				// Update position cache for future prediction and consistency checks
				posCache.Update(icao, pos, now)

				// Feed position into EKF track smoother with adaptive noise from GDOP/residual
				smoothed := trackManager.ProcessFix(icao, pos, now, pos.GDOP, pos.Residual)

				// Broadcast to live web map
				if webServer != nil {
					webServer.BroadcastPosition(icao, pos, smoothed)
				}

				fmt.Printf("\n============ MLAT POSITION ============\n")
				fmt.Printf("  ICAO:      %s\n", icao)
				fmt.Printf("  Latitude:  %.6f\n", pos.Latitude)
				fmt.Printf("  Longitude: %.6f\n", pos.Longitude)
				fmt.Printf("  Altitude:  %.0f m (%.0f ft)\n", pos.Altitude, pos.Altitude*3.28084)
				fmt.Printf("  GDOP:      %.2f\n", pos.GDOP)
				fmt.Printf("  Residual:  %.1f m\n", pos.Residual)
				fmt.Printf("  Sensors:   %d\n", pos.NumSensor)
				if adsbNote != "" {
					fmt.Print(adsbNote)
				}
				if smoothed != nil {
					fmt.Printf("  [EKF] Smoothed: %.6f, %.6f, %.0fm | %.0f kts hdg %.0f | VS %.0f fpm\n",
						smoothed.Latitude, smoothed.Longitude, smoothed.Altitude,
						smoothed.GroundSpeedKts, smoothed.HeadingDeg, smoothed.VerticalRateFpm)
				}
				for i, r := range readings {
					fmt.Printf("    [%d] Sensor=%d  Lat=%.4f  Lon=%.4f  T=%d ns\n",
						i+1, r.SensorID, r.Latitude, r.Longitude, r.Timestamp)
				}
				fmt.Printf("=======================================\n\n")
			}
		}
	}
}

func main() {
	var NrnProtocol = protocol.ID("neuron/ADSB/0.0.2")

	locationOverrides := initLocationOverrides()
	log.Printf("[INIT] Loaded %d sensor location overrides", len(locationOverrides))

	trackManager = mlat.NewTrackManager()
	clockCal = mlat.NewClockCalibrator(cornwallRefLat, cornwallRefLon)
	posCache = mlat.NewPositionCache()

	// Initialize HCS attestation publisher
	hcsAccountID := os.Getenv("hedera_id")
	hcsPrivKey := os.Getenv("private_key")
	if hcsAccountID != "" && hcsPrivKey != "" {
		pub, err := mlat.NewHCSPublisher(hcsAccountID, hcsPrivKey)
		if err != nil {
			log.Printf("[HCS] Failed to initialize publisher: %v", err)
		} else {
			hcsPublisher = pub
			defer hcsPublisher.Close()
			log.Printf("[HCS] Publisher ready")
		}
	} else {
		log.Println("[HCS] hedera_id or private_key not set, skipping HCS attestation")
	}

	// Start live web map server
	webServer = mlat.NewWebServer(":8080")
	webServer.Start()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go mlatProcessor(ctx)

	log.Println("[INIT] Starting MLAT buyer, connecting to Neuron network...")

	neuronsdk.LaunchSDK(
		"0.1",
		NrnProtocol,
		nil,
		func(ctx context.Context, h host.Host, b *commonlib.NodeBuffers) {
			h.SetStreamHandler(NrnProtocol, func(streamHandler network.Stream) {
				defer streamHandler.Close()

				peerID := streamHandler.Conn().RemotePeer()
				b.SetStreamHandler(peerID, &streamHandler)

				override, hasOverride := locationOverrides[peerID]
				if hasOverride {
					log.Printf("[STREAM] Connected to peer %s (known: %.4f, %.4f, %.1fm)",
						peerID, override.Lat, override.Lon, override.Alt)
				} else {
					log.Printf("[STREAM] Connected to peer %s (using reported location)", peerID)
				}

				agg := getAggregator()

				for {
					if network.Stream.Conn(streamHandler).IsClosed() {
						log.Printf("[STREAM] Disconnected: %s", peerID)
						break
					}

					streamHandler.SetReadDeadline(time.Now().Add(5 * time.Second))

					lengthBuf := make([]byte, 1)
					if err := readExact(streamHandler, lengthBuf); err != nil {
						if err != io.EOF {
							log.Printf("[STREAM] Read error from %s: %v", peerID, err)
						}
						break
					}

					totalPacketSize := int(lengthBuf[0])
					if totalPacketSize == 0 {
						continue
					}

					packetBytes := make([]byte, totalPacketSize)
					if err := readExact(streamHandler, packetBytes); err != nil {
						if err != io.EOF {
							log.Printf("[STREAM] Packet read error from %s: %v", peerID, err)
						}
						break
					}

					if len(packetBytes) < minFixedSize {
						continue
					}

					offset := 0
					sensorID := int64FromByte(packetBytes[offset : offset+sensorIDSize])
					offset += sensorIDSize

					sensorLatitude := float64FromByte(packetBytes[offset : offset+sensorLatitudeSize])
					offset += sensorLatitudeSize

					sensorLongitude := float64FromByte(packetBytes[offset : offset+sensorLongitudeSize])
					offset += sensorLongitudeSize

					sensorAltitude := float64FromByte(packetBytes[offset : offset+sensorAltitudeSize])
					offset += sensorAltitudeSize

					secondsSinceMidnight := uint64FromByte(packetBytes[offset : offset+secondsSinceMidnightSize])
					offset += secondsSinceMidnightSize

					nanoseconds := uint64FromByte(packetBytes[offset : offset+nanosecondsSize])
					offset += nanosecondsSize

					rawModeS := packetBytes[offset:]

					if hasOverride {
						sensorLatitude = override.Lat
						sensorLongitude = override.Lon
						sensorAltitude = override.Alt
					}

					icao := mlat.ExtractICAO(rawModeS)
					if icao == "" {
						continue
					}

					timestampNs := secondsSinceMidnight*1_000_000_000 + nanoseconds

					reading := mlat.SensorReading{
						SensorID:  sensorID,
						Latitude:  sensorLatitude,
						Longitude: sensorLongitude,
						Altitude:  sensorAltitude,
						Timestamp: timestampNs,
						ModeS:     rawModeS,
						ICAOAddr:  icao,
					}

					agg.Add(reading)

					// Feed every reading to clock calibrator as potential beacon
					clockCal.ProcessBeaconFromRaw([]mlat.SensorReading{reading})

					// Extract ADS-B GPS position from DF17 for validation/hints
					if adsbPos := mlat.ExtractADSBPosition(rawModeS, cornwallRefLat, cornwallRefLon); adsbPos != nil {
						globalStats.mu.Lock()
						globalStats.adsbPositions++
						if globalStats.history[icao] == nil {
							globalStats.history[icao] = &AircraftHistory{}
						}
						globalStats.history[icao].ADSBPos = adsbPos
						globalStats.history[icao].ADSBTime = time.Now()
						globalStats.mu.Unlock()
					}

					globalStats.mu.Lock()
					globalStats.totalMessages++
					globalStats.mu.Unlock()
				}
			})
		},
		func(msg hedera.TopicMessage) {
			log.Printf("[TOPIC] Received topic message: %v", msg)
		},
		func(ctx context.Context, h host.Host, b *commonlib.NodeBuffers) {
			// Seller logic not needed
		},
		func(msg hedera.TopicMessage) {
			// Seller topic callback not needed
		},
	)
}
