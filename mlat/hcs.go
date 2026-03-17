// hcs.go
// Hedera Consensus Service (HCS) attestation publisher for MLAT position fixes.
// Every successful MLAT position is published to a Hedera topic as proof of
// computation on the decentralized network.

package mlat

import (
	"encoding/json"
	"log"
	"time"

	hedera "github.com/hashgraph/hedera-sdk-go/v2"
)

// fixMessage is the JSON payload published to HCS for each MLAT fix.
type fixMessage struct {
	ICAO        string  `json:"icao"`
	Lat         float64 `json:"lat"`
	Lon         float64 `json:"lon"`
	Alt         float64 `json:"alt"`
	GDOP        float64 `json:"gdop"`
	Residual    float64 `json:"residual"`
	Sensors     int     `json:"sensors"`
	Timestamp   string  `json:"ts"`
}

// publishJob holds one pending attestation.
type publishJob struct {
	icao    string
	pos     *Position
	sensors int
}

// HCSPublisher attests MLAT position fixes to a Hedera Consensus Service topic.
type HCSPublisher struct {
	client  *hedera.Client
	topicID hedera.TopicID
	jobs    chan publishJob
	done    chan struct{}
}

// NewHCSPublisher creates an HCSPublisher, configures the Hedera testnet client,
// and creates a new HCS topic to receive attestations.
// accountID must be in "0.0.XXXXXX" format.
// privateKey must be a hex-encoded secp256k1 (ECDSA) private key.
func NewHCSPublisher(accountID, privateKey string) (*HCSPublisher, error) {
	aid, err := hedera.AccountIDFromString(accountID)
	if err != nil {
		return nil, err
	}

	// The .buyer-env key is a raw hex secp256k1 key; try ECDSA first.
	pk, err := hedera.PrivateKeyFromStringECDSA(privateKey)
	if err != nil {
		// Fall back to Ed25519 in case the key format changes.
		pk, err = hedera.PrivateKeyFromStringEd25519(privateKey)
		if err != nil {
			return nil, err
		}
	}

	client := hedera.ClientForTestnet()
	client.SetOperator(aid, pk)

	// Create a new topic on the testnet. This costs a tiny amount of HBAR.
	resp, err := hedera.NewTopicCreateTransaction().
		SetTopicMemo("4DSky MLAT attestation").
		Execute(client)
	if err != nil {
		client.Close()
		return nil, err
	}

	receipt, err := resp.GetReceipt(client)
	if err != nil {
		client.Close()
		return nil, err
	}

	topicID := *receipt.TopicID
	log.Printf("[HCS] Created attestation topic: %s", topicID)

	p := &HCSPublisher{
		client:  client,
		topicID: topicID,
		jobs:    make(chan publishJob, 256),
		done:    make(chan struct{}),
	}

	go p.worker()

	return p, nil
}

// PublishFix enqueues an MLAT position fix for async HCS attestation.
// It returns immediately and never blocks the MLAT processor.
func (p *HCSPublisher) PublishFix(icao string, pos *Position, sensorCount int) {
	select {
	case p.jobs <- publishJob{icao: icao, pos: pos, sensors: sensorCount}:
	default:
		// Drop rather than block if the queue is full.
		log.Printf("[HCS] Warning: publish queue full, dropping fix for %s", icao)
	}
}

// Close drains pending jobs and releases resources.
func (p *HCSPublisher) Close() {
	close(p.jobs)
	<-p.done
	p.client.Close()
}

// worker reads from the jobs channel, rate-limits to 1 message per second
// (Hedera testnet throttle), and submits each fix as a JSON topic message.
func (p *HCSPublisher) worker() {
	defer close(p.done)

	// Rate limiter: one tick per second.
	ticker := time.NewTicker(time.Second)
	defer ticker.Stop()

	for job := range p.jobs {
		// Wait for the rate-limit tick before publishing.
		<-ticker.C

		msg := fixMessage{
			ICAO:      job.icao,
			Lat:       job.pos.Latitude,
			Lon:       job.pos.Longitude,
			Alt:       job.pos.Altitude,
			GDOP:      job.pos.GDOP,
			Residual:  job.pos.Residual,
			Sensors:   job.sensors,
			Timestamp: time.Now().UTC().Format(time.RFC3339),
		}

		payload, err := json.Marshal(msg)
		if err != nil {
			log.Printf("[HCS] JSON marshal error for %s: %v", job.icao, err)
			continue
		}

		_, err = hedera.NewTopicMessageSubmitTransaction().
			SetTopicID(p.topicID).
			SetMessage(payload).
			Execute(p.client)
		if err != nil {
			log.Printf("[HCS] Publish error for %s: %v", job.icao, err)
			continue
		}

		log.Printf("[HCS] Attested fix for %s -> topic %s | lat=%.6f lon=%.6f alt=%.0fm gdop=%.2f sensors=%d",
			job.icao, p.topicID, msg.Lat, msg.Lon, msg.Alt, msg.GDOP, msg.Sensors)
	}
}
