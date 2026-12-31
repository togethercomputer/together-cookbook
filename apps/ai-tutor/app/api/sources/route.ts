import Exa from "exa-js";

export type Source = { title: string; url: string; text: string };

const exa = new Exa(process.env.EXA_API_KEY);

export async function POST(request: Request) {
  const { topic, level } = await request.json();

  const { results } = await exa.search(`${topic}, explained for ${level} students`, {
    type: "auto",
    numResults: 5,
    contents: { text: { maxCharacters: 5000 } },
  });

  return Response.json(results.map(({ title, url, text }) => ({ title, url, text })));
}
