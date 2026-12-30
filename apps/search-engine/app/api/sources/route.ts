import Exa from "exa-js";

export type Source = { title: string; url: string; text: string; favicon?: string };

const exa = new Exa(process.env.EXA_API_KEY);

export async function POST(request: Request) {
  const { question } = await request.json();

  const { results } = await exa.search(question, {
    type: "auto",
    numResults: 6,
    contents: { text: { maxCharacters: 5000 } },
  });

  return Response.json(
    results.map(({ title, url, text, favicon }) => ({ title, url, text, favicon })),
  );
}
