import type { ReactNode } from "react";
import type { Resume } from "./resume";

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="grid gap-4 border-t border-stone-200 py-10 md:grid-cols-[10rem_1fr]">
      <h2 className="text-sm text-stone-500">{title}</h2>
      <div className="grid gap-8">{children}</div>
    </section>
  );
}

export function Site({ resume }: { resume: Resume }) {
  const { name, headline, about, location, experience, projects, education, skills } = resume;
  // Leave out anything that isn't a web or email address, such as a script
  const links = resume.links.filter(({ url }) => /^(https?|mailto):/i.test(url));

  return (
    <article className="bg-stone-50 px-6 py-16 font-[family-name:system-ui] text-stone-900 md:py-24">
      <div className="mx-auto max-w-3xl">
        <header className="pb-12">
          <p className="mb-6 text-stone-500">
            {name}
            {location && ` · ${location}`}
          </p>
          <h1 className="mb-6 text-4xl font-medium leading-tight tracking-tight md:text-5xl">
            {headline}
          </h1>
          <p className="max-w-xl text-lg leading-relaxed text-stone-600">{about}</p>
          <nav className="mt-8 flex flex-wrap gap-2">
            {links.map(({ label, url }) => (
              <a
                key={url}
                href={url}
                className="rounded-full border border-stone-300 px-4 py-1.5 text-sm hover:border-stone-900 hover:bg-stone-900 hover:text-white"
              >
                {label}
              </a>
            ))}
          </nav>
        </header>

        {experience.length > 0 && (
          <Section title="Experience">
            {experience.map(({ title, company, dates, highlights }, i) => (
              <div key={i}>
                <h3 className="flex flex-wrap justify-between gap-x-4 font-medium">
                  {title}, {company}
                  <span className="font-normal text-stone-500">{dates}</span>
                </h3>
                <ul className="mt-2 grid gap-1.5 leading-relaxed text-stone-600">
                  {highlights.map((highlight) => (
                    <li key={highlight}>{highlight}</li>
                  ))}
                </ul>
              </div>
            ))}
          </Section>
        )}

        {projects.length > 0 && (
          <Section title="Projects">
            <div className="grid gap-3 sm:grid-cols-2">
              {projects.map(({ name, description }) => (
                <div key={name} className="rounded-2xl bg-white p-5 shadow-sm">
                  <h3 className="mb-1 font-medium">{name}</h3>
                  <p className="text-sm leading-relaxed text-stone-600">{description}</p>
                </div>
              ))}
            </div>
          </Section>
        )}

        {education.length > 0 && (
          <Section title="Education">
            {education.map(({ school, degree, dates }, i) => (
              <div key={i}>
                <h3 className="flex flex-wrap justify-between gap-x-4 font-medium">
                  {school}
                  <span className="font-normal text-stone-500">{dates}</span>
                </h3>
                <p className="mt-1 text-stone-600">{degree}</p>
              </div>
            ))}
          </Section>
        )}

        {skills.length > 0 && (
          <Section title="Skills">
            <p className="leading-relaxed text-stone-600">{skills.join(" · ")}</p>
          </Section>
        )}
      </div>
    </article>
  );
}
