// WebSocket connection to the FastAPI backend
// Provides connect(), disconnect(), and sendAction(action)

const WS_URL = import.meta.env.VITE_WS_URL || "ws://localhost:8000/ws/live";

let socket = null;
let messageHandler = null;

export function connect(onMessage) {
  messageHandler = onMessage;
  socket = new WebSocket(WS_URL);

  socket.onopen = () => {
    console.log("[WS] connected to", WS_URL);
  };

  socket.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data);
      if (messageHandler) messageHandler(data);
    } catch (e) {
      console.error("[WS] parse error", e);
    }
  };

  socket.onerror = (e) => {
    console.error("[WS] error", e);
  };

  socket.onclose = (e) => {
    console.log("[WS] disconnected", e.code, e.reason);
  };
}

export function disconnect() {
  if (socket) {
    socket.close();
    socket = null;
  }
}

export function sendAction(action) {
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify(action));
  }
}
