// Named choices instead of raw sliders, grouped by the part of the eye they change.
import { useId } from "react";
import { type Info, InfoDialog, OPTION_INFO } from "./OptionInfo";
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
  info?: Info; // the biology behind the option, in a modal
};

function Choice({ legend, presets, value, onChange, disabled, note, info }: ChoiceProps) {
  const name = useId();
  const active = presets.find((preset) => preset.value === value);
  return (
    <fieldset className="choice" disabled={disabled}>
      <legend>
        {legend}
        {info && <InfoDialog info={info} />}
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
  pending: number; // how many settings differ from the ones the shown picture was run with
  onApply: () => void;
  onReset: () => void; // every setting back to its default, waiting to be applied
  atDefaults: boolean;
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

const OPTION_NAMES: Record<RunOption, string> = {
  foveated: "foveation", normalized: "normalization", opsin_gradient: "opsin gradient",
};

export function Controls({ settings, species, onChange, pending, onApply, onReset, atDefaults }: Props) {
  const lamId = useId();
  const seedId = useId();
  const manual = settings.lam !== null;
  const offered = (species?.options ?? []) as RunOption[];
  const active = offered.filter((option) => settings[option]);
  return (
    <form
      className="controls"
      onSubmit={(event) => {
        event.preventDefault();
        if (pending > 0) onApply();
      }}
    >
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
      <div className="apply-bar">
        <button type="button" className="reset-button" onClick={onReset} disabled={atDefaults}>
          Reset to defaults
        </button>
        <button type="submit" className="apply-button" disabled={pending === 0} aria-live="polite">
          {pending === 0 ? "Applied" : `Apply ${pending} ${pending === 1 ? "change" : "changes"}`}
        </button>
      </div>
    </form>
  );
}
