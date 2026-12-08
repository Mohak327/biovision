"""Human: three cone types, a fovea, centre-surround retina, V1 simple cells."""
from ..core.field import VisualField
from ..core.pipeline import Pipeline
from ..core.registry import species
from ..stages.receptive import RetinaClass
from .eye import EyeParams, Normalization, Rods, assemble

DESCRIPTION = (
    "Humans have three cone types (L, M, S) packed most densely at the fovea, "
    "optics sharp to about one arcminute, retinal cells that combine the cones into "
    "brightness, red-green and blue-yellow channels, and a cortex that analyses the image "
    "with oriented filters. At ordinary image sizes the human eye resolves more "
    "detail than the image contains."
)

CITATIONS = (
    "Derrington AM, Krauskopf J, Lennie P (1984). Chromatic mechanisms in lateral "
    "geniculate nucleus of macaque. J Physiol 357:241-265.",
    "Dacey DM (2000). Parallel pathways for spectral coding in primate retina. "
    "Annu Rev Neurosci 23:743-775.",
    "Curcio CA, Sloan KR, Kalina RE, Hendrickson AE (1990). Human photoreceptor "
    "topography. J Comp Neurol 292:497-523.",
    "Vienot F, Brettel H, Mollon JD (1999). Digital video colourmaps for checking "
    "the legibility of displays by dichromats. Color Res Appl 24:243-252.",
    "Hofer H, Carroll J, Neitz J, Neitz M, Williams DR (2005). Organization of the "
    "human trichromatic cone mosaic. J Neurosci 25:9669-9679.",
    "Croner LJ, Kaplan E (1995). Receptive fields of P and M ganglion cells across "
    "the primate retina. Vision Res 35:7-24.",
    "De Valois RL, Albrecht DG, Thorell LG (1982). Spatial frequency selectivity of "
    "cells in macaque visual cortex. Vision Res 22:545-559.",
    "Mullen KT (1985). The contrast sensitivity of human colour vision to red-green "
    "and blue-yellow chromatic gratings. J Physiol 359:381-400.",
    "Rucci M, Poletti M (2015). Control and functions of fixational eye movements. "
    "Annu Rev Vis Sci 1:499-518.",
    "Curcio CA, Allen KA, Sloan KR, et al. (1991). Distribution and morphology of human "
    "cone photoreceptors stained with anti-blue opsin. J Comp Neurol 312:610-624.",
    "Thibos LN, Ye M, Zhang X, Bradley A (1992). The chromatic eye: a new reduced-eye "
    "model of ocular chromatic aberration in humans. Appl Opt 31:3594-3600.",
    "Wandell BA. Useful numbers in vision science (a table published with "
    "Foundations of Vision, Sinauer 1995).",
    "Kaplan E, Shapley RM (1986). The primate retina contains two types of ganglion "
    "cells, with high and low contrast sensitivity. PNAS 83:2755-2757.",
    "Dacey DM, Petersen MR (1992). Dendritic field size and morphology of midget and "
    "parasol ganglion cells of the human retina. PNAS 89:9666-9670.",
    "Movshon JA, Thompson ID, Tolhurst DJ (1978). Spatial summation in the receptive "
    "fields of simple cells in the cat's striate cortex. J Physiol 283:53-77.",
    "Schiller PH (1992). The ON and OFF channels of the visual system. Trends "
    "Neurosci 15:86-92.",
    "Gjorgjieva J, Sompolinsky H, Meister M (2014). Benefits of pathway splitting in "
    "sensory coding. J Neurosci 34:12127-12144.",
    "Pattanaik SN, Ferwerda JA, Fairchild MD, Greenberg DP (1998). A multiscale model "
    "of adaptation and spatial vision for realistic image display. SIGGRAPH 98:287-298.",
    "Thomas MM, Lamb TD (1999). Light adaptation and dark adaptation of human rod "
    "photoreceptors measured from the a-wave of the electroretinogram. J Physiol "
    "518:479-496.",
    "Aguilar M, Stiles WS (1954). Saturation of the rod mechanism of the retina at "
    "high levels of stimulation. Optica Acta 1:59-65.",
)

# L cones for each M cone. Two is near the average; among people with normal
# colour vision it runs from 1.1 to 16.5 (Hofer et al. 2005).
LM_RATIO = 2.0
LM_RATIO_RANGE = (1.1, 16.5)
S_FRACTION = 0.10  # S cones are sparse (Hofer et al. 2005)


def cone_fractions(lm_ratio: float) -> tuple[float, float, float]:
    """The shares of L, M and S cones for a person with `lm_ratio` L cones per M cone."""
    if lm_ratio <= 0:
        raise ValueError(f"lm_ratio must be positive, got {lm_ratio}")
    middle = (1.0 - S_FRACTION) / (1.0 + lm_ratio)
    return (lm_ratio * middle, middle, S_FRACTION)


# Rods: about 92 million of them against 4.6 million cones (Curcio et al. 1990).
# They work in dim light, carry no colour, and join the cones' pathways.
RODS = Rods(
    # The rods' sensitivity (the scotopic luminosity function, peak near 500 nm)
    # over the display's primaries. Pattanaik et al. (1998) fit it from the CIE
    # tristimulus values: -0.702 X + 1.039 Y + 0.433 Z. Through the standard
    # matrix from linear sRGB to XYZ that is -0.060 R + 0.544 G + 0.360 B. A
    # negative weight is not a sensitivity, so red is set to 0 (an
    # approximation of this work), and the row is scaled to sum to 1 like the
    # cones' rows. Like them it is applied to the picture as stored.
    color=(0.0, 0.602, 0.398),
    # Along the ring where rods are densest there are 120,000 to 177,000 per
    # mm2 (Curcio et al. 1990, as quoted by later papers; the paper itself was
    # not read for this work). 120,000 per mm2 at 0.28 mm per degree (Curcio's
    # 0.350 mm for 1.25 degrees) is 9,400 per square degree: a spacing of
    # 0.0103 degrees. One density for the whole sheet is a simplification: real
    # rods thin out towards the centre and the far periphery.
    spacing_deg=0.0103,
    # The rod-free zone is 0.350 mm, or 1.25 degrees, across (Curcio et al.
    # 1990, abstract). Its radius.
    absent_within_deg=0.625,
    # One scotopic troland is about 8.6 photons absorbed per rod per second
    # (Thomas & Lamb 1999: 70 trolands is about 600 a second), where one
    # photopic troland is about 125 per cone (the mean of the L and M figures
    # below). White light has about 2.3 scotopic trolands for each photopic one
    # (quoted values for daylight sources run from 2.1 to 2.4; not checked
    # against a measured display spectrum). 8.6 * 2.3 / 125.
    catch=0.16,
    # Against a steady background a human rod's largest response falls as
    # I0 / (I0 + background), with I0 about 70 scotopic trolands, or 600
    # photons absorbed per rod per second (Thomas & Lamb 1999, abstract). By
    # that rule a rod has 3% of its range left at 2,000 scotopic trolands,
    # where Aguilar & Stiles (1954) found the rod system saturated.
    saturation_photons_per_s=600.0,
    # By the chromatic eye's formula below, 498 nm (the rod pigment's peak) is
    # 0.37 dioptres from the 555 nm in focus. The focus does not move and the
    # pupil does not open in the dark here; in a real eye both do.
    defocus_d=0.37,
)

# Contrast gain control in the cortex (Carandini & Heeger 2012), used only by a
# run that asks for it (`run(normalized=True)`; phase 4 of the audit).
NORMALIZATION = Normalization(
    # The mean pool of the three bundled samples at 128 px across 60 degrees:
    # 0.0164, 0.0124 and 0.0158. Measured for this work; a calibration at that
    # size (with the mean-level cells, which are not pooled, it was 0.0177 at
    # 96 px and 0.0254 at 64 px, where the cortex has fewer scales).
    typical_pool=0.015,
    # V1 cells are half-saturated at a contrast of about 0.1 to 0.3 (Albrecht
    # & Hamilton 1982, quoted from memory), against a typical local contrast
    # of natural pictures of about 0.3 to 0.4: about a third of the typical
    # pool. An estimate.
    semi_saturation=0.3,
)

PARAMS = EyeParams(
    receptor_names=("L", "M", "S"),
    # Linear RGB to LMS (Vienot et al. 1999), rows scaled to sum to 1.
    color_matrix=((0.2730, 0.6643, 0.0629),
                  (0.1002, 0.7876, 0.1122),
                  (0.0178, 0.1096, 0.8726)),
    type_fractions=cone_fractions(LM_RATIO),  # 0.60, 0.30, 0.10
    colocated=False,
    blur_sigma_deg=0.007,  # point spread about 1 arcmin wide
    lattice="foveated",
    spacing_deg=0.008,  # foveal cone spacing about 0.5 arcmin (Curcio et al. 1990)
    e2_deg=2.0,  # spacing doubles by about 2 degrees eccentricity
    center_sigma_deg=0.05,  # midget cell centre (Croner & Kaplan 1995)
    surround_sigma_deg=0.5,
    surround_weight=0.7,
    # V1 cells cover many octaves (De Valois et al. 1982). A scale whose wavelength
    # is under two pixels is left out, so a picture across 60 degrees uses the
    # first two up to 191 px, three from 192 px and all four from 384 px.
    cortex_sf_cpd=(0.2, 0.8, 1.6, 3.2),
    # Retinal cells combine the cones into three channels (Derrington, Krauskopf &
    # Lennie 1984; Dacey 2000). Each channel's gain lets it fill its firing range
    # (Laughlin 1981); the colour signals are small, so their gains are large.
    # Gains were chosen by measurement on the three samples at 96 px: the best
    # noisy reconstruction with under 0.1% of cells clipped and no loss with
    # ideal neurons (30.7 dB real, 38.4 dB ideal, 0.055% clipped at worst).
    retina_classes=(
        RetinaClass("luminance", (0.5, 0.5, 0.0), gain=1.5, surround_weight=0.7),
        RetinaClass("red_green", (1.0, -1.0, 0.0), gain=8.0, surround_weight=0.7),
        RetinaClass("blue_yellow", (-0.5, -0.5, 1.0), gain=3.0, surround_weight=0.7),
    ),
    # Natural images have less contrast at fine scales (Field 1987), so the
    # fine cortex cells get more gain. Measured on the three samples at 256 px:
    # 2 at every finer scale; 3 clips cells and costs over 5 dB with ideal neurons.
    cortex_gains=(1.0, 2.0, 2.0, 2.0),
    # Colour is seen at lower resolution than brightness (Mullen 1985): the
    # finest scale has luminance cells only (class 0), a third of the cells.
    cortex_types=(None, None, None, (0,)),
    # While fixating, the eye drifts and makes microsaccades of under a degree;
    # over a few seconds the gaze covers about the foveola, a degree across
    # (Rucci & Poletti 2015). A disc of half that width. Measured at 96 px with
    # four looks: 0.1, 0.25 and 0.5 degrees give 31.0, 31.7 and 32.2 dB with
    # real neurons against 30.6 with one look.
    fixation_deg=0.25,
    # Cortical magnification M(E) = 17.3 / (E + 0.75) mm/deg (Horton & Hoyt
    # 1991), used only by a foveated run. At 128 px it gains about 7 dB within
    # 3 degrees of the centre of gaze and costs 2.5 dB over the picture, with
    # real neurons, so it is off by default.
    cortex_e2_deg=0.75,
    # The eye cannot focus every wavelength at once: its power changes by about
    # 2 dioptres across the visible spectrum. The chromatic eye of Thibos et al.
    # (1992) gives the refraction, in dioptres relative to 589 nm, as
    # 1.68524 - 0.63346 / (wavelength in micrometres - 0.21410). With 555 nm in
    # focus (the peak of daylight sensitivity; an assumption), the cones' peak
    # wavelengths of about 565, 545 and 440 nm are 0.05, 0.06 and 0.95 dioptres
    # out. A cone's signal from an RGB picture spans many wavelengths, so one
    # defocus per cone type is a first approximation. The formula's constants
    # are quoted from memory of the paper; they give 2.1 dioptres from 400 to
    # 700 nm, which agrees with the published total.
    chromatic_defocus_d=(0.05, 0.06, 0.95),
    # Pupil diameter in daylight; it ranges from 2 mm in bright light to 8 mm in
    # the dark (Wandell's table of useful numbers). 3 mm blurs the S cones' light
    # by 2.4 arcminutes.
    pupil_mm=3.0,
    # The centre of the fovea has no S cones: a zone about 100 micrometres, or
    # 0.35 degrees, across (Curcio et al. 1991). The radius, for each cone type.
    absent_within_deg=(0.0, 0.0, 0.175),
    # Separate ON and OFF cells. The retina sends increments and decrements
    # through different cells (Schiller 1992), and a cortical simple cell is
    # half-wave rectified: it fires for one sign of its drive and is nearly
    # silent otherwise (Movshon, Thompson & Tolhurst 1978), with a partner of
    # the opposite sign. A pair carries the same signal with far fewer spikes
    # than one cell around a resting rate (Gjorgjieva, Sompolinsky & Meister
    # 2014). 1 spike/s is "little or no spontaneous activity" as a number: it
    # is quoted from memory of the simple-cell literature and was not checked
    # against a source. Measured at 128 px: 0, 1 and 5 spikes/s give 36.8, 36.3
    # and 35.1 dB with real neurons, against 30.0 with one cell.
    spontaneous_hz=1.0,
    # `jitter` is left at 0. Real cones are not on a perfect lattice (Hirsch &
    # Miller 1987), but no figure for the disorder could be checked for this
    # work. Measured at 0.1 and 0.2 of the spacing across 1 degree: no change.
    # The pupil also sets the light level for `run(photons_per_s=...)`: retinal
    # illuminance in trolands is luminance (cd/m2) times pupil area (mm2), and one
    # troland is about 137 photons absorbed per second by an L cone and 110 by an
    # M cone (Psychtoolbox, ComputePhotopigmentBleaching: 560 nm, CIE 10-degree
    # cone fundamentals). Through 3 mm, 1 cd/m2 is about 900 photons per cone per
    # second. No figure for S cones was found.
    # `transmission` is left at 1 for every cone type. The lens and the macular
    # pigment absorb short wavelengths before they reach the S cones, but no
    # value could be checked against a source for this work (from memory, a
    # macular density of 0.35 at 460 nm and a lens density of a few tenths, so
    # roughly 0.3 to 0.5 for S). Measured at 0.3: -0.2 dB in a lit room.
    rods=RODS,
    normalization=NORMALIZATION,
)

# Parasol cells: the retina's other main class of ganglion cell, about 10% of
# them against the midget cells' 80% (Dacey 2000). They carry luminance only,
# through a larger centre and with a higher contrast gain. The three classes
# above are all midget-like. Both ratios are quoted from memory and were not
# checked against the papers for this work:
# - centre radius about 3 times a midget cell's at the same eccentricity
#   (Croner & Kaplan 1995, their tables of centre radii; Dacey & Petersen 1992
#   for the dendritic fields), no unit;
# - contrast gain about 8 times (Kaplan & Shapley 1986), no unit.
# The class is not in PARAMS. Across 60 degrees its centre is under half a
# pixel, like the midget centre, so it is a second luminance class with more
# gain, and at 8 times it fails both guards the gains were chosen under.
# Measured at 128 px: 36.9 dB real and 35.3 ideal against 36.3 and 42.1
# without it, with 1.4% of signals past the firing range. At a gain of 2
# (1.3 times) it gives 37.2 and 42.5 dB and passes them at 128 px, but clips
# 0.115% at 96 px, and that is not the published cell. To add it: replace(PARAMS, retina_classes=PARAMS.retina_classes + (PARASOL,)).
PARASOL_CENTER_RATIO = 3.0
PARASOL_GAIN_RATIO = 8.0
PARASOL = RetinaClass("parasol", (0.5, 0.5, 0.0),
                      gain=PARASOL_GAIN_RATIO * PARAMS.retina_classes[0].gain,
                      surround_weight=0.7, center_scale=PARASOL_CENTER_RATIO)


@species.register("human")
def build(field: VisualField, density: float = 1.0,
          neuron_density: float = 1.0) -> Pipeline:
    return assemble("human", field, PARAMS, DESCRIPTION, CITATIONS, density, neuron_density)
