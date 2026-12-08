// Named choices instead of raw sliders, grouped by the part of the eye they change.
import { useId, useRef } from "react";
import type { RunOption, Settings, SpeciesInfo } from "../api";
import {
  DENSITY_PRESETS, FOV_PRESETS, NEURON_PRESETS, type Preset, SIZE_PRESETS, WINDOW_PRESETS,
  capitalised,
} from "../presets";

type ChoiceProps = {
  legend: string;
  presets: Preset[];
  value: number;
  onChange: (value: number) => void;
  disabled?: boolean;
  note?: string;
  info?: string; // background on the biology, behind an "i" button
};

/** The biology behind an option, in a modal dialog: Esc, the Close button or a click outside closes it. */
function InfoDialog({ title, text }: { title: string; text: string }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  return (
    <>
      <button
        type="button"
        className="info-button"
        aria-label={`About ${title.toLowerCase()}`}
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
        <h3 id={titleId}>{title}</h3>
        <p>{text}</p>
        <div className="info-actions">
          <button type="button" className="info-close" onClick={() => dialog.current?.close()}>
            Close
          </button>
        </div>
      </dialog>
    </>
  );
}

function Choice({ legend, presets, value, onChange, disabled, note, info }: ChoiceProps) {
  const name = useId();
  const active = presets.find((preset) => preset.value === value);
  return (
    <fieldset className="choice" disabled={disabled}>
      <legend>
        {legend}
        {info && <InfoDialog title={legend} text={info} />}
      </legend>
      <div className="choice-options">
        {presets.map((preset) => (
          <label key={preset.value} className="choice-option">
            <input
              type="radio"
              name={name}
              checked={preset.value === value}
              onChange={() => onChange(preset.value)}
            />
            <span>{capitalised(preset.label)}</span>
          </label>
        ))}
      </div>
      <p className="choice-hint">{note ?? active?.hint ?? `${value}`}</p>
    </fieldset>
  );
}

type Props = {
  settings: Settings;
  species: SpeciesInfo | undefined;
  onChange: (patch: Partial<Settings>) => void;
};

const NOISE_PRESETS: Preset[] = [
  { value: 1, label: "real neurons", hint: "spikes arrive at random, as in a living cell" },
  { value: 0, label: "ideal neurons", hint: "exact spike counts, with no randomness" },
];

const FOVEATION_PRESETS: Preset[] = [
  { value: 0, label: "off", hint: "every cortex cell fires for the same share of the spikes" },
  { value: 1, label: "on", hint: "more cortex, so more spikes, near the centre of gaze (sharper there, softer at the edges)" },
];

const NORMALIZATION_PRESETS: Preset[] = [
  { value: 0, label: "off", hint: "each cell answers to its own input alone" },
  { value: 1, label: "on", hint: "each cell is divided by its neighbours' activity, so faint pictures drive it harder" },
];

const GRADIENT_PRESETS: Preset[] = [
  { value: 0, label: "off", hint: "UV and green cones are mixed evenly across the eye" },
  { value: 1, label: "on", hint: "UV cones look at the sky above the horizon, green cones at the ground below it" },
];

// Background for each species' own options. Evolutionary reasons are given as
// proposals, never as one settled cause.
const OPTION_INFO: Record<RunOption, string> = {
  foveated:
    "Human cones are packed most densely in the fovea, the small central part of the visual " +
    "field used for detailed fixation, and sampling grows sparser with eccentricity; the visual " +
    "cortex likewise gives far more of itself to the centre (Horton & Hoyt 1991). This supports " +
    "fine detail where gaze is directed, while the wide periphery covers a large field and helps " +
    "orient gaze. In evolutionary terms it is a specialization consistent with animals that rely " +
    "on directed gaze and detailed inspection; no single selective cause is settled. Here it " +
    "moves the cortex's spikes towards the centre of the picture, with the same total.",
  normalized:
    "Many neurons divide their response by the pooled activity of their neighbours (divisive " +
    "normalization; Carandini & Heeger 2012). It keeps cells within their firing range across " +
    "bright and dim, busy and plain scenes, and it is found in many brain areas and species, " +
    "which suggests a general-purpose computation rather than one adaptation. Here each cortex " +
    "cell is divided by the activity of the cells that overlap it.",
  opsin_gradient:
    "In the mouse, cones in the lower retina, which view the sky, mostly carry the UV-sensitive " +
    "opsin, and cones in the upper retina, which view the ground, mostly carry the green-" +
    "sensitive one (Szél et al. 1992; Baden et al. 2013). The sky is rich in short wavelengths and " +
    "the ground in green. One proposed benefit is better contrast for dark shapes against the " +
    "bright sky, such as a bird of prey overhead (Baden et al. 2013); that is one hypothesis among " +
    "others. Here UV cones fill the top of the picture and green cones the bottom.",
};

const OPTION_NAMES: Record<RunOption, string> = {
  foveated: "foveation", normalized: "normalization", opsin_gradient: "opsin gradient",
};

export function Controls({ settings, species, onChange }: Props) {
  const lamId = useId();
  const seedId = useId();
  const manual = settings.lam !== null;
  const offered = (species?.options ?? []) as RunOption[];
  const active = offered.filter((option) => settings[option]);
  return (
    <form className="controls" onSubmit={(event) => event.preventDefault()}>
      <h2>Change the eye</h2>
      <Choice
        legend="How long it looks"
        presets={WINDOW_PRESETS}
        value={settings.window_ms}
        onChange={(window_ms) => onChange({ window_ms })}
      />
      <Choice
        legend="How its neurons fire"
        presets={NOISE_PRESETS}
        value={settings.noise ? 1 : 0}
        onChange={(value) => onChange({ noise: value === 1 })}
      />
      <Choice
        legend="Picture detail"
        presets={SIZE_PRESETS}
        value={settings.size_px}
        onChange={(size_px) => onChange({ size_px })}
      />
      <details className="advanced">
        <summary>
          More about the eye
          {active.length > 0 && (
            <span className="fold-note"> · {active.map((option) => OPTION_NAMES[option]).join(" and ")} on</span>
          )}
        </summary>
        <Choice
          legend="Receptors in the eye"
          presets={DENSITY_PRESETS}
          value={settings.density}
          onChange={(density) => onChange({ density })}
        />
        <Choice
          legend="Cells in the cortex"
          presets={NEURON_PRESETS}
          value={settings.neuron_density}
          onChange={(neuron_density) => onChange({ neuron_density })}
          disabled={species ? !species.has_cortex : false}
          note={species && !species.has_cortex ? `The ${species.name} has no cortex stage.` : undefined}
        />
        <Choice
          legend="How much of its view the picture fills"
          presets={FOV_PRESETS}
          value={settings.fov_deg}
          onChange={(fov_deg) => onChange({ fov_deg })}
        />
        {offered.includes("foveated") && (
          <Choice
            legend="Foveation"
            presets={FOVEATION_PRESETS}
            info={OPTION_INFO.foveated}
            value={settings.foveated ? 1 : 0}
            onChange={(value) => onChange({ foveated: value === 1 })}
          />
        )}
        {offered.includes("normalized") && (
          <Choice
            legend="Contrast normalization"
            presets={NORMALIZATION_PRESETS}
            info={OPTION_INFO.normalized}
            value={settings.normalized ? 1 : 0}
            onChange={(value) => onChange({ normalized: value === 1 })}
          />
        )}
        {offered.includes("opsin_gradient") && (
          <Choice
            legend="Opsin gradient"
            presets={GRADIENT_PRESETS}
            info={OPTION_INFO.opsin_gradient}
            value={settings.opsin_gradient ? 1 : 0}
            onChange={(value) => onChange({ opsin_gradient: value === 1 })}
          />
        )}
        <label className="field">
          <input
            type="checkbox"
            checked={!manual}
            onChange={(event) => onChange({ lam: event.target.checked ? null : 0.001 })}
          />
          Set the smoothing from the spike noise
        </label>
        {manual && (
          <label className="field" htmlFor={lamId}>
            Smoothing strength (lambda)
            <input
              id={lamId}
              type="number"
              min={0.00001}
              step="any"
              value={settings.lam ?? 0.001}
              onChange={(event) => {
                const lam = Number(event.target.value);
                if (lam > 0) onChange({ lam });
              }}
            />
          </label>
        )}
        <label className="field" htmlFor={seedId}>
          Random seed for the spikes
          <input
            id={seedId}
            type="number"
            min={0}
            step={1}
            value={settings.seed}
            onChange={(event) => onChange({ seed: Math.max(0, Math.floor(Number(event.target.value) || 0)) })}
          />
        </label>
      </details>
    </form>
  );
}
