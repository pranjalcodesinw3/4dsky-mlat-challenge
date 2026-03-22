package mlat

import (
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"sync"
	"time"
)

// positionEvent is the JSON payload sent to SSE clients and stored in the buffer.
type positionEvent struct {
	ICAO            string  `json:"icao"`
	Latitude        float64 `json:"lat"`
	Longitude       float64 `json:"lon"`
	Altitude        float64 `json:"alt"`
	GDOP            float64 `json:"gdop"`
	Residual        float64 `json:"residual"`
	NumSensor       int     `json:"num_sensor"`
	GroundSpeedKts  float64 `json:"speed_kts"`
	HeadingDeg      float64 `json:"heading"`
	VerticalRateFpm float64 `json:"vs_fpm"`
	Smoothed        bool    `json:"smoothed"`
	Timestamp       int64   `json:"ts"` // Unix milliseconds
}

// sseClient represents a connected SSE subscriber.
type sseClient struct {
	ch chan string
}

// WebServer embeds an HTTP server that exposes live MLAT positions.
type WebServer struct {
	addr string
	srv  *http.Server

	mu       sync.Mutex
	clients  map[*sseClient]struct{}
	recents  []positionEvent // ring buffer, capped at 100
}

// NewWebServer returns a WebServer that will listen on addr (e.g. ":8080").
func NewWebServer(addr string) *WebServer {
	ws := &WebServer{
		addr:    addr,
		clients: make(map[*sseClient]struct{}),
		recents: make([]positionEvent, 0, 100),
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/", ws.handleRoot)
	mux.HandleFunc("/api/positions", ws.handlePositions)
	mux.HandleFunc("/api/stream", ws.handleStream)

	ws.srv = &http.Server{
		Addr:    addr,
		Handler: mux,
	}
	return ws
}

// Start begins listening in a background goroutine. It returns immediately.
func (ws *WebServer) Start() {
	go func() {
		log.Printf("[WEB] Live map available at http://localhost%s", ws.addr)
		if err := ws.srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Printf("[WEB] Server error: %v", err)
		}
	}()
}

// BroadcastPosition stores the fix and pushes it to all SSE clients.
// Call this after every successful MLAT fix.
func (ws *WebServer) BroadcastPosition(icao string, pos *Position, smoothed *SmoothedPosition) {
	// Filter out clearly bad fixes before broadcasting to the map
	if pos.Altitude < 0 || pos.Altitude > 15500 { // above ~50,000 ft is unrealistic for commercial
		return
	}
	if pos.GDOP > 50 { // poor geometry, skip for visualization
		return
	}
	ev := positionEvent{
		ICAO:      icao,
		Latitude:  pos.Latitude,
		Longitude: pos.Longitude,
		Altitude:  pos.Altitude,
		GDOP:      pos.GDOP,
		Residual:  pos.Residual,
		NumSensor: pos.NumSensor,
		Timestamp: time.Now().UnixMilli(),
	}
	if smoothed != nil {
		ev.GroundSpeedKts = smoothed.GroundSpeedKts
		ev.HeadingDeg = smoothed.HeadingDeg
		ev.VerticalRateFpm = smoothed.VerticalRateFpm
		ev.Latitude = smoothed.Latitude
		ev.Longitude = smoothed.Longitude
		ev.Altitude = smoothed.Altitude
		ev.Smoothed = true
	}

	payload, err := json.Marshal(ev)
	if err != nil {
		return
	}
	msg := fmt.Sprintf("data: %s\n\n", payload)

	ws.mu.Lock()
	// Store in recent buffer (capped at 100)
	if len(ws.recents) >= 100 {
		ws.recents = ws.recents[1:]
	}
	ws.recents = append(ws.recents, ev)

	// Broadcast to clients (non-blocking)
	for c := range ws.clients {
		select {
		case c.ch <- msg:
		default:
		}
	}
	ws.mu.Unlock()
}

// handleRoot serves the self-contained Leaflet map page.
func (ws *WebServer) handleRoot(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	fmt.Fprint(w, indexHTML)
}

// handlePositions returns the recent positions buffer as JSON.
func (ws *WebServer) handlePositions(w http.ResponseWriter, r *http.Request) {
	ws.mu.Lock()
	snapshot := make([]positionEvent, len(ws.recents))
	copy(snapshot, ws.recents)
	ws.mu.Unlock()

	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Access-Control-Allow-Origin", "*")
	json.NewEncoder(w).Encode(snapshot)
}

// handleStream is the SSE endpoint.
func (ws *WebServer) handleStream(w http.ResponseWriter, r *http.Request) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "streaming not supported", http.StatusInternalServerError)
		return
	}

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("Access-Control-Allow-Origin", "*")

	client := &sseClient{ch: make(chan string, 64)}

	ws.mu.Lock()
	ws.clients[client] = struct{}{}
	ws.mu.Unlock()

	defer func() {
		ws.mu.Lock()
		delete(ws.clients, client)
		ws.mu.Unlock()
	}()

	// Send a keepalive comment every 15 s so proxies don't time out.
	ticker := time.NewTicker(15 * time.Second)
	defer ticker.Stop()

	for {
		select {
		case msg := <-client.ch:
			fmt.Fprint(w, msg)
			flusher.Flush()
		case <-ticker.C:
			fmt.Fprint(w, ": keepalive\n\n")
			flusher.Flush()
		case <-r.Context().Done():
			return
		}
	}
}

// indexHTML is the complete self-contained web page served at /.
const indexHTML = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>4DSky MLAT Live Tracker</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<style>
.icao-label { background:rgba(0,0,0,0.7)!important; border:1px solid rgba(88,166,255,0.4)!important; color:#58a6ff!important; font-family:'JetBrains Mono',monospace; font-size:10px!important; padding:1px 4px!important; border-radius:3px!important; box-shadow:none!important; }
.icao-label::before { border-right-color:rgba(0,0,0,0.7)!important; }
</style>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { background: #0d1117; color: #c9d1d9; font-family: 'Segoe UI', monospace; }
  #map { width: 100vw; height: 100vh; }

  /* Override Leaflet tile pane for dark feel */
  .leaflet-tile { filter: brightness(0.8) saturate(0.7) hue-rotate(180deg) invert(1); }

  #panel {
    position: absolute;
    top: 12px; right: 12px;
    z-index: 1000;
    background: rgba(13,17,23,0.92);
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 14px 18px;
    min-width: 230px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.6);
  }
  #panel h2 {
    font-size: 15px;
    font-weight: 700;
    color: #58a6ff;
    margin-bottom: 10px;
    letter-spacing: 0.5px;
  }
  .stat-row { display: flex; justify-content: space-between; margin: 4px 0; font-size: 13px; }
  .stat-label { color: #8b949e; }
  .stat-value { color: #e6edf3; font-weight: 600; }

  #log {
    position: absolute;
    bottom: 12px; left: 12px;
    z-index: 1000;
    background: rgba(13,17,23,0.88);
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 8px 12px;
    width: 420px;
    max-height: 160px;
    overflow-y: auto;
    font-size: 11px;
    font-family: monospace;
    color: #7ee787;
  }
  #log div { border-bottom: 1px solid #21262d; padding: 2px 0; }

  .legend {
    position: absolute;
    bottom: 12px; right: 12px;
    z-index: 1000;
    background: rgba(13,17,23,0.88);
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 8px 12px;
    font-size: 12px;
  }
  .legend-row { display: flex; align-items: center; gap: 6px; margin: 3px 0; }
  .dot { width: 12px; height: 12px; border-radius: 50%; display: inline-block; }

  /* Leaflet popup dark theme */
  .leaflet-popup-content-wrapper {
    background: #161b22;
    color: #c9d1d9;
    border: 1px solid #30363d;
    border-radius: 6px;
    box-shadow: 0 4px 16px rgba(0,0,0,0.5);
  }
  .leaflet-popup-tip { background: #161b22; }
  .leaflet-popup-content { font-size: 12px; font-family: monospace; line-height: 1.6; }
</style>
</head>
<body>
<div id="map"></div>

<div id="panel">
  <h2>&#9992; 4DSky MLAT Live Tracker</h2>
  <div class="stat-row"><span class="stat-label">Sensors online</span><span class="stat-value" id="s-sensors">9</span></div>
  <div class="stat-row"><span class="stat-label">Tracked aircraft</span><span class="stat-value" id="s-aircraft">0</span></div>
  <div class="stat-row"><span class="stat-label">MLAT fixes</span><span class="stat-value" id="s-fixes">0</span></div>
  <div class="stat-row"><span class="stat-label">SSE status</span><span class="stat-value" id="s-sse" style="color:#f85149">disconnected</span></div>
</div>

<div id="log"></div>

<div class="legend">
  <div class="legend-row"><span class="dot" style="background:#3fb950"></span>GDOP &lt; 10 (good)</div>
  <div class="legend-row"><span class="dot" style="background:#d29922"></span>GDOP &lt; 30 (fair)</div>
  <div class="legend-row"><span class="dot" style="background:#f85149"></span>GDOP &ge; 30 (poor)</div>
  <div class="legend-row"><span class="dot" style="background:#58a6ff; border-radius:2px;"></span>Sensor station</div>
</div>

<script>
(function () {
  // Map centred on Cornwall / Scilly Isles
  const map = L.map('map', { zoomControl: true }).setView([50.05, -6.0], 9);

  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 17,
    attribution: '&copy; OpenStreetMap contributors'
  }).addTo(map);

  // ---- Sensor markers ----
  const sensors = [
    [50.102509, -5.68199,  'Sensor 1'],
    [49.95967,  -6.28422,  'Sensor 2'],
    [49.94661,  -6.33147,  'Sensor 3'],
    [49.89252,  -6.34473,  'Sensor 4'],
    [49.91428,  -6.29487,  'Sensor 5'],
    [50.10246,  -5.66815,  'Sensor 6'],
    [50.15498,  -5.65337,  'Sensor 7'],
    [50.09917,  -5.55674,  'Sensor 8'],
    [50.20571,  -5.49855,  'Sensor 9'],
  ];

  const sensorIcon = L.divIcon({
    html: '<div style="width:14px;height:14px;border-radius:3px;background:#58a6ff;border:2px solid #fff;opacity:0.9;"></div>',
    className: '',
    iconSize: [14, 14],
    iconAnchor: [7, 7],
  });

  sensors.forEach(([lat, lon, name]) => {
    L.marker([lat, lon], { icon: sensorIcon })
      .bindPopup('<b>' + name + '</b><br>Lat: ' + lat.toFixed(5) + '<br>Lon: ' + lon.toFixed(5))
      .addTo(map);
  });

  // ---- State ----
  const aircraft = {};   // icao -> { marker, trails: [[lat,lon],...], polyline }
  let fixCount = 0;

  function gdopColor(gdop) {
    if (gdop < 10) return '#3fb950';
    if (gdop < 30) return '#d29922';
    return '#f85149';
  }

  function makeIcon(color, heading) {
    const rot = (heading || 0);
    return L.divIcon({
      html: '<div style="font-size:20px;color:' + color + ';text-shadow:0 0 6px ' + color + ',0 0 2px #000;transform:rotate(' + rot + 'deg);line-height:1;">&#9992;</div>',
      className: '',
      iconSize: [20, 20],
      iconAnchor: [10, 10],
    });
  }

  function popupHTML(d) {
    const altFt = (d.alt * 3.28084).toFixed(0);
    const altM  = d.alt.toFixed(0);
    let html = '<b style="color:#58a6ff;font-size:13px;">' + d.icao + '</b><br>';
    html += 'Lat: ' + d.lat.toFixed(5) + '&nbsp;&nbsp;Lon: ' + d.lon.toFixed(5) + '<br>';
    html += 'Alt: ' + altFt + ' ft (' + altM + ' m)<br>';
    if (d.speed_kts > 0) {
      html += 'Speed: ' + d.speed_kts.toFixed(0) + ' kts&nbsp;&nbsp;Hdg: ' + d.heading.toFixed(0) + '&deg;<br>';
      html += 'VS: ' + d.vs_fpm.toFixed(0) + ' fpm<br>';
    }
    html += 'GDOP: ' + d.gdop.toFixed(1) + '&nbsp;&nbsp;Sensors: ' + d.num_sensor + '<br>';
    html += 'Residual: ' + d.residual.toFixed(0) + ' m<br>';
    html += d.smoothed ? '<span style="color:#3fb950">&#10003; EKF smoothed</span>' : '<span style="color:#8b949e">raw fix</span>';
    return html;
  }

  function handleFix(d) {
    fixCount++;
    document.getElementById('s-fixes').textContent = fixCount;

    const color = gdopColor(d.gdop);

    if (!aircraft[d.icao]) {
      // New aircraft
      const marker = L.marker([d.lat, d.lon], { icon: makeIcon(color, d.heading) })
        .addTo(map)
        .bindPopup(popupHTML(d))
        .bindTooltip(d.icao.toUpperCase(), { permanent: true, direction: 'right', offset: [12, 0], className: 'icao-label' });
      const poly = L.polyline([], { color: color, weight: 1.5, opacity: 0.5 }).addTo(map);
      aircraft[d.icao] = { marker, poly, trail: [] };
    }

    const ac = aircraft[d.icao];

    // Update marker
    ac.marker.setLatLng([d.lat, d.lon]);
    ac.marker.setIcon(makeIcon(color, d.heading));
    ac.marker.setPopupContent(popupHTML(d));

    // Update trail (last 10 points)
    ac.trail.push([d.lat, d.lon]);
    if (ac.trail.length > 10) ac.trail.shift();
    ac.poly.setLatLngs(ac.trail);
    ac.poly.setStyle({ color: color });

    // Update aircraft count
    document.getElementById('s-aircraft').textContent = Object.keys(aircraft).length;

    // Log entry
    const altFt = (d.alt * 3.28084).toFixed(0);
    addLog(d.icao + '  ' + d.lat.toFixed(4) + ', ' + d.lon.toFixed(4) + '  ' + altFt + ' ft  GDOP ' + d.gdop.toFixed(1));
  }

  function addLog(msg) {
    const log = document.getElementById('log');
    const div = document.createElement('div');
    div.textContent = new Date().toISOString().substring(11, 19) + '  ' + msg;
    log.insertBefore(div, log.firstChild);
    // Keep at most 40 entries
    while (log.children.length > 40) log.removeChild(log.lastChild);
  }

  // ---- Load recent positions on startup ----
  fetch('/api/positions')
    .then(r => r.json())
    .then(list => { if (Array.isArray(list)) list.forEach(handleFix); })
    .catch(() => {});

  // ---- SSE stream ----
  function connect() {
    const sseStatus = document.getElementById('s-sse');
    const es = new EventSource('/api/stream');

    es.onopen = function () {
      sseStatus.textContent = 'connected';
      sseStatus.style.color = '#3fb950';
    };

    es.onmessage = function (e) {
      try {
        const d = JSON.parse(e.data);
        handleFix(d);
      } catch (_) {}
    };

    es.onerror = function () {
      sseStatus.textContent = 'reconnecting...';
      sseStatus.style.color = '#d29922';
      es.close();
      setTimeout(connect, 3000);
    };
  }

  connect();
})();
</script>
</body>
</html>`
