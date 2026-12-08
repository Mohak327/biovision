"""Mouse: two cone types (UV and green), coarse uniform sampling, low-frequency V1."""
from ..core.field import VisualField
from ..core.pipeline import Pipeline
from ..core.registry import species
from .eye import EyeParams, OpsinGradient, assemble

DESCRIPTION = (
    "Mice see with about a hundred times less acuity than humans: roughly half a "
    "cycle per degree. They have two cone types, one tuned to ultraviolet and one "
    "to green, and almost no sensitivity to red. This models the cone pathway in "
    "daylight; the mouse retina is otherwise dominated by rods."
)

CITATIONS = (
    "Prusky GT, West PW, Douglas RM (2000). Behavioral assessment of visual acuity "
    "in mice and rats. Vision Res 40:2201-2209.",
    "Jacobs GH, Neitz J, Deegan JF (1991). Retinal receptors in rodents maximally "
    "sensitive to ultraviolet light. Nature 353:655-656.",
    "Niell CM, Stryker MP (2008). Highly selective receptive fields in mouse visual "
    "cortex. J Neurosci 28:7520-7536.",
    "Stone C, Pinto LH (1993). Response properties of ganglion cells in the isolated "
    "mouse retina. Vis Neurosci 10:31-39.",
    "Sakatani T, Isa T (2007). Quantitative analysis of spontaneous saccade-like rapid "
    "eye movements in C57BL/6 mice. Neurosci Res 58:324-331.",
    "Szel A, Rohlich P, Caffe AR, Juliusson B, Aguirre G, Van Veen T (1992). Unique "
    "topographic separation of two spectral classes of cones in the mouse retina. "
    "J Comp Neurol 325:327-342.",
    "Applebury ML, Antoch MP, Baxter LC, et al. (2000). The murine cone photoreceptor: "
    "a single cone type expresses both S and M opsins with retinal spatial patterning. "
    "Neuron 27:513-523.",
    "Baden T, Schubert T, Chang L, et al. (2013). A tale of two retinal domains: "
    "near-optimal sampling of achromatic contrasts in natural scenes through "
    "asymmetric photoreceptor distribution. Neuron 80:1206-1217.",
)

# The opsin gradient (Szel et al. 1992; Applebury et al. 2000; Baden et al.
# 2013). The ventral retina, which sees the sky above the horizon, has cones
# that are mostly UV-sensitive (S opsin, many co-expressing M); the dorsal
# retina, which sees the ground, has mostly M cones and a few true UV cones.
# A cone that co-expresses both is counted here by the opsin that dominates.
# The shares (0.9 and 0.05 UV) and the 10 degree width of the change are
# estimates read from those papers' maps, not fitted values. Used only by a
# graded run; off by default.
OPSIN_GRADIENT = OpsinGradient(above=(0.9, 0.1), below=(0.05, 0.95), width_deg=10.0)

PARAMS = EyeParams(
    receptor_names=("UV", "M"),
    # UV opsin (360 nm) is approximated from blue; M opsin (508 nm) from green.
    color_matrix=((0.00, 0.10, 0.90),
                  (0.05, 0.85, 0.10)),
    type_fractions=(0.5, 0.5),
    colocated=False,
    blur_sigma_deg=0.3,
    lattice="square",
    spacing_deg=1.0,  # Nyquist limit 0.5 cycles/degree (Prusky et al. 2000)
    center_sigma_deg=1.0,  # ganglion cell centres span several degrees (Stone & Pinto 1993)
    surround_sigma_deg=4.0,
    surround_weight=0.7,
    cortex_sf_cpd=(0.04, 0.16),  # Niell & Stryker 2008: preferred about 0.04 cycles/degree
    # An estimate, not a published figure: one receptor spacing. A mouse's
    # saccades average 9 degrees (Sakatani & Isa 2007); how far its eye strays
    # between them was not found in the literature. Measured at 128 px with eight
    # looks and ideal neurons: 0.25, 0.5, 1 and 2 degrees give 15.14, 15.26, 15.40
    # and 15.44 dB against 14.95 with one look.
    fixation_deg=1.0,
    # Separate ON and OFF cells. Mouse V1 simple cells have separate ON and OFF
    # subregions and sum them linearly, then rectify (Niell & Stryker 2008), as
    # in other mammals; the retina's ganglion cells are ON and OFF types too.
    # 1 spike/s stands for "nearly silent at rest" and was not checked against
    # a source. Measured at 128 px, five seeds: 0, 1 and 5 spikes/s give 14.20,
    # 14.12 and 14.05 dB with real neurons, against 12.89 with one cell.
    spontaneous_hz=1.0,
    opsin_gradient=OPSIN_GRADIENT,
)


@species.register("mouse")
def build(field: VisualField, density: float = 1.0,
          neuron_density: float = 1.0) -> Pipeline:
    return assemble("mouse", field, PARAMS, DESCRIPTION, CITATIONS, density, neuron_density)
