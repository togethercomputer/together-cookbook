type Call = {
  microphone: MediaStream;
  signal: AbortSignal; // hangs up
  onReady: () => void;
  onCaption: (text: string, isFinal: boolean) => void;
};

/** Sends the microphone to Together AI until you hang up or the call drops. */
export async function runCall({ microphone, signal, onReady, onCaption }: Call) {
  const session = await fetch("/api/session", { method: "POST", signal });
  if (!session.ok) throw new Error("The session route failed");
  const { clientSecret, model } = await session.json();

  const connection = new RTCPeerConnection({
    // The STUN server tells the browser its public address
    iceServers: [{ urls: "stun:stun.cloudflare.com:3478" }],
  });
  connection.addTrack(microphone.getAudioTracks()[0], microphone);
  const events = connection.createDataChannel("oai-events");

  const callEnded = new Promise<void>((resolve) => {
    signal.addEventListener("abort", () => resolve());
    // Some networks block calls, so don't wait for more than 10 seconds
    const timeout = setTimeout(resolve, 10_000);
    connection.onconnectionstatechange = () => {
      if (connection.connectionState === "failed") resolve();
    };
    events.onmessage = ({ data }) => {
      const event = JSON.parse(data);
      switch (event.type) {
        case "session.created":
          clearTimeout(timeout);
          return onReady();
        case "conversation.item.input_audio_transcription.delta":
          return onCaption(event.delta, false);
        case "conversation.item.input_audio_transcription.completed":
          return onCaption(event.transcript, true);
        case "error":
          console.error("The call ended:", event.error);
          return resolve();
      }
    };
  });

  try {
    // Offer the call, and apply the answer
    const publicAddress = findPublicAddress(connection);
    await connection.setLocalDescription();
    await publicAddress;
    const response = await fetch("https://api.together.ai/v1/realtime/calls", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${clientSecret}`,
        "Content-Type": "application/sdp",
        "X-Together-Model": model,
      },
      body: connection.localDescription!.sdp,
      signal,
    });
    const answer = await response.text();
    if (!response.ok) throw new Error(`The call was refused: ${answer}`);
    await connection.setRemoteDescription({ type: "answer", sdp: answer });

    await callEnded;
  } finally {
    connection.close();
  }
}

/** Waits up to 3 seconds for the browser to find its public IPv4 address. */
function findPublicAddress(connection: RTCPeerConnection) {
  return new Promise<void>((resolve) => {
    setTimeout(resolve, 3000);
    connection.onicecandidate = ({ candidate }) => {
      const isPublic = candidate?.type === "srflx" && !candidate.address?.includes(":");
      if (!candidate || isPublic) resolve();
    };
  });
}
