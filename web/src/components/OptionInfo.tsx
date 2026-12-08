// The biology behind each species-only option: a modal with a diagram and short sections.
import { type ReactNode, useId, useRef } from "react";
import type { RunOption } from "../api";

export type Info = {
  title: string;
  summary: string;
  figure: ReactNode;
  caption: string;
  sections: { heading: string; text: string }[];
  sources: { label: string; doi: string }[];
};

/** A repeatable stream of numbers in [0, 1), so a diagram is the same on every render. */
function seeded(seed: number) {
  let state = seed;
  return () => {
    state = (state * 1664525 + 1013904223) % 4294967296;
    return state / 4294967296;
  };
}

/** Cones packed tightly at the centre of gaze, sparser outwards; the density curve beside them. */
function FoveaFigure() {
  const dots: [number, number, number][] = [];
  for (let radius = 0, ring = 0; radius < 62; ring += 1) {
    const spacing = 2.2 * (1 + radius / 9);
    const count = ring === 0 ? 1 : Math.max(6, Math.round((2 * Math.PI * radius) / spacing));
    for (let i = 0; i < count; i += 1) {
      const angle = (2 * Math.PI * i) / count + ring * 0.37;
      dots.push([70 + radius * Math.cos(angle), 70 + radius * Math.sin(angle), Math.min(1.6, 0.6 + radius / 60)]);
    }
    radius += spacing;
  }
  const curve = Array.from({ length: 61 }, (_, i) => {
    const eccentricity = (i - 30) / 30; // -1 to 1 across the plot
    const density = 1 / (1 + Math.abs(eccentricity) * 9) ** 2;
    return `${i === 0 ? "M" : "L"}${170 + i * 2.6},${118 - density * 86}`;
  }).join("");
  return (
    <svg viewBox="0 0 340 140" role="img" aria-label="Cones dense at the centre of gaze and sparse towards the edge, with a density curve that peaks sharply at the centre">
      <circle cx="70" cy="70" r="64" className="fig-frame" />
      {dots.map(([x, y, r], i) => <circle key={i} cx={x} cy={y} r={r} className="fig-cone" />)}
      <text x="70" y="137" className="fig-label" textAnchor="middle">the retina, face on</text>
      <path d="M170,118 H330" className="fig-axis" />
      <path d={curve} className="fig-curve" />
      <text x="248" y="18" className="fig-label" textAnchor="middle">fovea</text>
      <text x="250" y="133" className="fig-label" textAnchor="middle">distance from the centre of gaze</text>
    </svg>
  );
}

/** One cell's drive divided by the pooled activity of the cells around it. */
function NormalizationFigure() {
  const around = Array.from({ length: 8 }, (_, i) => {
    const angle = (2 * Math.PI * i) / 8;
    return [70 + 42 * Math.cos(angle), 70 + 42 * Math.sin(angle)] as const;
  });
  return (
    <svg viewBox="0 0 340 140" role="img" aria-label="A cell surrounded by neighbouring cells whose summed activity divides the cell's own response">
      {around.map(([x, y], i) => (
        <g key={i}>
          <line x1={x} y1={y} x2="70" y2="70" className="fig-axis" />
          <circle cx={x} cy={y} r="9" className="fig-neighbour" />
        </g>
      ))}
      <circle cx="70" cy="70" r="14" className="fig-cell" />
      <text x="70" y="137" className="fig-label" textAnchor="middle">a cell and its neighbours</text>
      <text x="250" y="52" className="fig-formula" textAnchor="middle">its own drive</text>
      <path d="M180,66 H320" className="fig-rule" />
      <text x="250" y="90" className="fig-formula" textAnchor="middle">a constant + neighbours' activity</text>
      <text x="250" y="122" className="fig-label" textAnchor="middle">= the response it sends on</text>
    </svg>
  );
}

/** The mouse's view: UV cones above the horizon, green cones below it. */
function OpsinFigure() {
  const random = seeded(7);
  const dots = [];
  for (let row = 0; row < 9; row += 1) {
    for (let col = 0; col < 16; col += 1) {
      const elevation = 4 - row; // above the horizon is positive
      const uvShare = 0.05 + 0.85 / (1 + Math.exp(-elevation * 1.4));
      const uv = random() < uvShare;
      dots.push(<circle key={`${row}-${col}`} cx={20 + col * 17} cy={14 + row * 13.5} r="4" className={uv ? "fig-uv" : "fig-green"} />);
    }
  }
  return (
    <svg viewBox="0 0 340 140" role="img" aria-label="Cone types across the mouse's view: mostly UV cones above the horizon, mostly green cones below it">
      <rect x="6" y="4" width="284" height="62" rx="6" className="fig-sky" />
      <rect x="6" y="66" width="284" height="62" rx="6" className="fig-ground" />
      {dots}
      <path d="M6,66 H290" className="fig-horizon" />
      <text x="296" y="40" className="fig-label">sky</text>
      <text x="296" y="104" className="fig-label">ground</text>
      <text x="148" y="138" className="fig-label" textAnchor="middle">
        <tspan className="fig-key-uv">●</tspan> UV cones   <tspan className="fig-key-green">●</tspan> green cones
      </text>
    </svg>
  );
}

export const OPTION_INFO: Record<RunOption, Info> = {
  foveated: {
    title: "Foveation",
    summary: "The human eye sees finest where it looks, and coarsely everywhere else.",
    figure: <FoveaFigure />,
    caption: "Cones crowd together in the fovea and spread out with distance from it.",
    sections: [
      {
        heading: "What the eye does",
        text: "Cones are packed most densely in the fovea, the small central part of the visual " +
          "field used for detailed fixation, and grow sparser with eccentricity. The visual cortex " +
          "does the same: it gives far more of itself to the centre than to the edge.",
      },
      {
        heading: "Why it might help",
        text: "Fine detail is kept where gaze is directed, while the wide periphery covers a large " +
          "field and helps decide where to look next. It is a specialization consistent with " +
          "animals that rely on directed gaze and detailed inspection; no single selective cause " +
          "is settled.",
      },
      {
        heading: "In this model",
        text: "The cortex's spikes move towards the centre of the picture, with the same total. " +
          "The centre gets sharper and the edges softer: about +7 dB within 3 degrees of the " +
          "centre and -2.5 dB over the whole picture, at 128 px.",
      },
    ],
    sources: [
      { label: "Curcio et al. 1990", doi: "10.1002/cne.902920402" },
      { label: "Horton & Hoyt 1991", doi: "10.1001/archopht.1991.01080060080030" },
    ],
  },
  normalized: {
    title: "Contrast normalization",
    summary: "A cell's answer is scaled by how busy its neighbours are.",
    figure: <NormalizationFigure />,
    caption: "Each cell's drive is divided by the pooled activity around it.",
    sections: [
      {
        heading: "What the eye does",
        text: "Many neurons in the retina and visual cortex divide their response by the summed " +
          "activity of the cells around them.",
      },
      {
        heading: "Why it might help",
        text: "It keeps cells inside their firing range in bright and dim, busy and plain scenes. " +
          "It is found in many brain areas and many species, which suggests a general-purpose " +
          "computation rather than one adaptation.",
      },
      {
        heading: "In this model",
        text: "Each cortex cell is divided by the activity of the cells that overlap it, and the " +
          "decoder undoes it exactly. It costs about 2.4 dB with real neurons at 128 px, even on " +
          "low-contrast pictures.",
      },
    ],
    sources: [{ label: "Carandini & Heeger 2012", doi: "10.1038/nrn3136" }],
  },
  opsin_gradient: {
    title: "Opsin gradient",
    summary: "A mouse sees the sky with UV cones and the ground with green ones.",
    figure: <OpsinFigure />,
    caption: "The share of each cone type changes across the horizon.",
    sections: [
      {
        heading: "What the eye does",
        text: "Cones in the lower retina, which view the sky, mostly carry the UV-sensitive opsin. " +
          "Cones in the upper retina, which view the ground, mostly carry the green-sensitive one.",
      },
      {
        heading: "Why it might help",
        text: "The sky is rich in short wavelengths and the ground in green. One proposed benefit is " +
          "better contrast for dark shapes against the bright sky, such as a bird of prey " +
          "overhead. That is one hypothesis among others.",
      },
      {
        heading: "In this model",
        text: "UV cones fill the top of the picture and green cones the bottom. With ideal neurons " +
          "the top keeps its blue better and its green worse, and the bottom the reverse; with " +
          "real neurons spike noise hides most of the difference.",
      },
    ],
    sources: [
      { label: "Szél et al. 1992", doi: "10.1002/cne.903250302" },
      { label: "Applebury et al. 2000", doi: "10.1016/S0896-6273(00)00062-3" },
      { label: "Baden et al. 2013", doi: "10.1016/j.neuron.2013.09.030" },
    ],
  },
};

/** The "i" button and its modal: Esc, the Close button or a click outside closes it. */
export function InfoDialog({ info }: { info: Info }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  return (
    <>
      <button
        type="button"
        className="info-button"
        aria-label={`About ${info.title.toLowerCase()}`}
        aria-haspopup="dialog"
        onClick={() => dialog.current?.showModal()}
      >
        i
      </button>
      <dialog
        ref={dialog}
        className="info-dialog"
        aria-labelledby={titleId}
        onClick={(event) => {
          if (event.target === dialog.current) dialog.current.close(); // the backdrop
        }}
      >
        <h3 id={titleId}>{info.title}</h3>
        <p className="info-summary">{info.summary}</p>
        <figure className="info-figure">
          {info.figure}
          <figcaption>{info.caption}</figcaption>
        </figure>
        {info.sections.map((section) => (
          <section key={section.heading} className="info-section">
            <h4>{section.heading}</h4>
            <p>{section.text}</p>
          </section>
        ))}
        <p className="info-sources">
          Sources:{" "}
          {info.sources.map((source, i) => (
            <span key={source.doi}>
              {i > 0 && "; "}
              <a href={`https://doi.org/${source.doi}`} target="_blank" rel="noopener noreferrer">
                {source.label}
              </a>
            </span>
          ))}
          .
        </p>
        <div className="info-actions">
          <button type="button" className="info-close" onClick={() => dialog.current?.close()}>
            Close
          </button>
        </div>
      </dialog>
    </>
  );
}
