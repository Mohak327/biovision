// Named choices in place of raw numbers, and the words the page uses.
import type { RunOption, Settings, SpeciesInfo } from "./api";

export type Preset = { value: number; label: string; hint: string };

export const WINDOW_PRESETS: Preset[] = [
  { value: 30, label: "glance", hint: "30 ms of spikes" },
  { value: 100, label: "look", hint: "100 ms of spikes" },
  { value: 1000, label: "stare", hint: "1 s of spikes" },
];

export const DENSITY_PRESETS: Preset[] = [
  { value: 0.25, label: "quarter", hint: "a quarter of the receptors" },
  { value: 1, label: "real", hint: "the real animal" },
  { value: 4, label: "4×", hint: "four times the receptors" },
  { value: 16, label: "16×", hint: "sixteen times the receptors" },
];

export const NEURON_PRESETS: Preset[] = [
  { value: 0.25, label: "quarter", hint: "a quarter of the cortex cells" },
  { value: 1, label: "real", hint: "the real animal" },
  { value: 4, label: "4×", hint: "four times the cortex cells" },
];

export const FOV_PRESETS: Preset[] = [
  { value: 10, label: "phone", hint: "a phone at arm's length, 10°" },
  { value: 30, label: "monitor", hint: "a desk monitor, 30°" },
  { value: 60, label: "cinema", hint: "a cinema screen, 60°" },
  { value: 120, label: "surround", hint: "most of your view, 120°" },
];

export const SIZE_PRESETS: Preset[] = [
  { value: 96, label: "96 px", hint: "96 pixels across; the quickest" },
  { value: 128, label: "128 px", hint: "128 pixels across" },
  { value: 256, label: "256 px", hint: "256 pixels across; the human eye takes a minute or two and about 1.3 GB of memory" },
  { value: 512, label: "512 px", hint: "512 pixels across; fly and mouse only for now. The human eye needs over 3 GB and its solve does not yet settle" },
];

export const DEFAULT_SETTINGS: Settings = {
  species: "human",
  size_px: 96,
  fov_deg: 60,
  window_ms: 100,
  noise: true,
  lam: null,
  seed: 0,
  density: 1,
  neuron_density: 1,
  foveated: false,
  normalized: false,
  opsin_gradient: false,
};

const RUN_OPTIONS: RunOption[] = ["foveated", "normalized", "opsin_gradient"];

/** Every setting at its default, for the eye already chosen. */
export function defaultsFor(species: string): Settings {
  return { ...DEFAULT_SETTINGS, species };
}

/** The settings a draft has changed from the ones the shown picture was run with. */
export function changedSettings(draft: Settings, applied: Settings): (keyof Settings)[] {
  return (Object.keys(draft) as (keyof Settings)[]).filter((key) => draft[key] !== applied[key]);
}

/** The settings with every option the species does not offer switched off. */
export function offeredOnly(settings: Settings, species: SpeciesInfo | undefined): Settings {
  if (!species) return settings;
  const off = RUN_OPTIONS.filter((option) => settings[option] && !species.options.includes(option));
  return off.length ? { ...settings, ...Object.fromEntries(off.map((option) => [option, false])) } : settings;
}

export function presetLabel(presets: Preset[], value: number): string {
  return presets.find((preset) => preset.value === value)?.label ?? String(value);
}

// Colour always means a receptor type, here and in every chart.
const VIOLET = "#5b4bd6";
const GREEN = "#2e9e6b";
const AMBER = "#e0a021";
const MAGENTA = "#c13fa0";
const BLUE = "#3f7be0";

export const RECEPTOR_COLORS: Record<string, string> = {
  L: AMBER, M: GREEN, S: VIOLET, UV: MAGENTA, blue: BLUE, green: GREEN,
};

export const RECEPTOR_NAMES: Record<string, string> = {
  L: "long-wave cones", M: "middle-wave cones", S: "short-wave cones",
  UV: "ultraviolet receptors", blue: "blue receptors", green: "green receptors",
};

const STAGE_LABELS: Record<string, string> = {
  color: "receptor colours",
  optics: "optics",
  mosaic: "mosaic",
  photons: "photon noise",
  rods: "rods",
  center_surround: "retina",
  gabor: "cortex",
  rate: "firing rate",
  spikes: "spikes",
  decoding: "decoding",
};

const STAGE_TEXT: Record<string, string> = {
  color: "Light is split by what each receptor type can absorb.",
  optics: "The lens and cornea blur the picture slightly before it lands.",
  mosaic: "Receptors sample the picture only where they sit.",
  photons: "Light arrives as photons, so in dim light each receptor's signal is noisy.",
  rods: "In dim light the rods' signal joins the cones' pathways.",
  center_surround: "Retinal cells compare each spot with its surroundings, and combine receptor types into brightness and colour signals.",
  gabor: "Cortex cells respond to edges at particular angles and sizes.",
  rate: "Each response becomes a firing rate around the cell's resting rate.",
  spikes: "The cell fires a countable number of spikes in the time allowed.",
  decoding: "The picture is rebuilt from the spike counts alone.",
};

/** A label standing on its own starts with a capital; the same name inside a sentence does not. */
export const capitalised = (text: string): string => text.charAt(0).toUpperCase() + text.slice(1);

export const stageLabel = (name: string): string => STAGE_LABELS[name] ?? name.replaceAll("_", " ");
export const stageText = (name: string): string => STAGE_TEXT[name] ?? "";
