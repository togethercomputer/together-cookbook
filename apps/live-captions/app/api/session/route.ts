const MODEL = "nvidia/parakeet-tdt-0.6b-v3";

export async function POST() {
  const response = await fetch("https://api.together.ai/v1/realtime/client_secrets", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${process.env.TOGETHER_API_KEY}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ session: { model: MODEL } }),
  });

  if (!response.ok) {
    console.error("No client secret:", response.status, await response.text());
    return new Response("Couldn't start a session", { status: 502 });
  }

  const { value } = await response.json();
  return Response.json({ clientSecret: value, model: MODEL });
}
