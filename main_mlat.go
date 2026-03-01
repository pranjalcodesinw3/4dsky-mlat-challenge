// main_mlat.go
// MLAT-enabled ADS-B buyer that calculates aircraft positions from multiple sensors.
//
// To use: rename or remove main.go, then run:
//   go run main_mlat.go --port=6653 --mode=peer --buyer-or-seller=buyer --list-of-sellers-source=env --envFile=.buyer-env

package main

import (
	"context"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"io"
	"log"
	"math"
	"sync"
	"time"

	"quickstart/aggregator"
	"quickstart/mlat"

	neuronsdk "github.com/NeuronInnovations/neuron-go-hedera-sdk"
	commonlib "github.com/NeuronInnovations/neuron-go-hedera-sdk/common-lib"

	"github.com/hashgraph/hedera-sdk-go/v2"
	"github.com/libp2p/go-libp2p/core/host"
	"github.com/libp2p/go-libp2p/core/network"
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
)

// Global aggregator for collecting readings across all streams
var (
	globalAggregator *aggregator.Aggregator
	aggregatorOnce   sync.Once
)

func getAggregator() *aggregator.Aggregator {
	aggregatorOnce.Do(func() {
		globalAggregator = aggregator.New(5 * time.Second)
	})
	return globalAggregator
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
	bits := binary.BigEndian.Uint64(bytes)
	return int64(bits)
}

func uint64FromByte(bytes []byte) uint64 {
	return binary.BigEndian.Uint64(bytes)
}

// extractICAO extracts the 24-bit ICAO address from a Mode-S message
// For DF17 (ADS-B) only - as per challenge requirements
func extractICAO(rawModeS []byte) string {
	if len(rawModeS) < 4 {
		return ""
	}

	// Downlink format is in first 5 bits
	df := (rawModeS[0] >> 3) & 0x1F

	// DF17 only for this challenge (ADS-B extended squitter)
	if df == 17 {
		return hex.EncodeToString(rawModeS[1:4])
	}

	return ""
}

// mlatProcessor runs in background, checking aggregator and running MLAT
func mlatProcessor(ctx context.Context) {
	ticker := time.NewTicker(50 * time.Millisecond)
	defer ticker.Stop()

	statsTicker := time.NewTicker(5 * time.Second)
	defer statsTicker.Stop()

	agg := getAggregator()

	for {
		select {
		case <-ctx.Done():
			return
		case <-statsTicker.C:
			aircraft, readings := agg.Stats()
			log.Printf("[MLAT] Stats: %d aircraft tracked, %d total readings buffered", aircraft, readings)
			agg.Cleanup()
		case <-ticker.C:
			// Check for aircraft with enough readings for MLAT
			readyICAOs := agg.GetReadyForMLAT()

			for _, icao := range readyICAOs {
				readings := agg.GetReadingsForMLAT(icao)
				if len(readings) < 4 {
					continue
				}

				// Run MLAT calculation
				pos, err := mlat.CalculatePosition(readings)
				if err != nil {
					log.Printf("[MLAT] Error calculating position for %s: %v", icao, err)
					continue
				}
				if pos == nil {
					continue
				}

				// Output the calculated position
				fmt.Printf("\n========== MLAT POSITION ==========\n")
				fmt.Printf("Aircraft ICAO: %s\n", icao)
				fmt.Printf("Position: Lat=%.6f, Lon=%.6f, Alt=%.0fm\n", pos.Latitude, pos.Longitude, pos.Altitude)
				fmt.Printf("Sensors used: %d\n", len(readings))
				for i, r := range readings {
					fmt.Printf("  Sensor %d (ID=%d): Lat=%.4f, Lon=%.4f, Time=%dns\n",
						i+1, r.SensorID, r.Latitude, r.Longitude, r.Timestamp)
				}
				fmt.Printf("====================================\n\n")
			}
		}
	}
}

func main() {
	var NrnProtocol = protocol.ID("neuron/ADSB/0.0.2")

	// Start MLAT processor in background
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go mlatProcessor(ctx)

	log.Println("[MLAT] Starting MLAT-enabled ADS-B buyer...")

	neuronsdk.LaunchSDK(
		"0.1",
		NrnProtocol,
		nil,
		func(ctx context.Context, h host.Host, b *commonlib.NodeBuffers) {
			h.SetStreamHandler(NrnProtocol, func(streamHandler network.Stream) {
				defer streamHandler.Close()

				peerID := streamHandler.Conn().RemotePeer()
				b.SetStreamHandler(peerID, &streamHandler)

				log.Printf("[STREAM] Connected to peer %s", peerID)

				agg := getAggregator()

				for {
					if network.Stream.Conn(streamHandler).IsClosed() {
						log.Printf("[STREAM] Connection closed: %s", peerID)
						break
					}

					streamHandler.SetReadDeadline(time.Now().Add(5 * time.Second))

					// Read length byte
					lengthBuf := make([]byte, 1)
					if err := readExact(streamHandler, lengthBuf); err != nil {
						if err != io.EOF {
							log.Printf("[STREAM] Read error: %v", err)
						}
						break
					}

					totalPacketSize := int(lengthBuf[0])
					if totalPacketSize == 0 {
						continue
					}

					// Read packet
					packetBytes := make([]byte, totalPacketSize)
					if err := readExact(streamHandler, packetBytes); err != nil {
						if err != io.EOF {
							log.Printf("[STREAM] Packet read error: %v", err)
						}
						break
					}

					if len(packetBytes) < minFixedSize {
						continue
					}

					// Parse packet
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

					// Extract ICAO address from Mode-S message
					icao := extractICAO(rawModeS)
					if icao == "" {
						continue
					}

					// Convert timestamp to nanoseconds since midnight
					timestampNs := secondsSinceMidnight*1e9 + nanoseconds

					// Create sensor reading
					reading := mlat.SensorReading{
						SensorID:  sensorID,
						Latitude:  sensorLatitude,
						Longitude: sensorLongitude,
						Altitude:  sensorAltitude,
						Timestamp: timestampNs,
						ModeS:     rawModeS,
						ICAOAddr:  icao,
					}

					// Add to aggregator
					agg.Add(reading)

					// Log reception (reduced verbosity)
					log.Printf("[RX] ICAO=%s Sensor=%d ModeS=%x", icao, sensorID, rawModeS)
				}
			})
		},
		func(msg hedera.TopicMessage) {
			log.Printf("[TOPIC] %v", msg)
		},
		func(ctx context.Context, h host.Host, b *commonlib.NodeBuffers) {
			// Seller logic (not used)
		},
		func(msg hedera.TopicMessage) {
			// Seller topic callback (not used)
		},
	)
}
