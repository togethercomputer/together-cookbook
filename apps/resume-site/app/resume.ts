import { z } from "zod";

export const resumeSchema = z.object({
  name: z.string(),
  headline: z.string().describe("What this person does, in under 12 words"),
  about: z.string().describe("Two or three sentences in the first person"),
  location: z.string().nullable(),
  links: z.array(
    z.object({
      label: z.string().describe("Such as Email, GitHub, or LinkedIn"),
      url: z.string().describe("Starts with https:// or mailto:"),
    }),
  ),
  experience: z.array(
    z.object({
      title: z.string(),
      company: z.string(),
      dates: z.string().describe("Such as 2021 – 2024 or 2024 – Present"),
      highlights: z.array(z.string()).describe("Up to three, one sentence each"),
    }),
  ),
  projects: z.array(z.object({ name: z.string(), description: z.string() })),
  education: z.array(z.object({ school: z.string(), degree: z.string(), dates: z.string() })),
  skills: z.array(z.string()),
});

export type Resume = z.infer<typeof resumeSchema>;
