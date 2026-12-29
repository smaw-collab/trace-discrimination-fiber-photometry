"""Combined analyzer classes (preprocessing + stats + plotting mixins).

    from analyzer import PhotometryAnalyzer, ExtinctionAnalyzer, HabituationAnalyzer

The public API is identical to the original notebook classes.
"""
from preprocessing import (PhotometryPreprocessingMixin, ExtinctionPreprocessingMixin, HabituationPreprocessingMixin)
from stats import (PhotometryStatsMixin, ExtinctionStatsMixin, HabituationStatsMixin)
from plotting import (PhotometryPlottingMixin, ExtinctionPlottingMixin, HabituationPlottingMixin)


class PhotometryAnalyzer(PhotometryPreprocessingMixin, PhotometryStatsMixin, PhotometryPlottingMixin):
    """Training-phase analyzer."""


class ExtinctionAnalyzer(ExtinctionPreprocessingMixin, ExtinctionStatsMixin, ExtinctionPlottingMixin,
                         PhotometryStatsMixin, PhotometryPlottingMixin):
    """Extinction-phase analyzer.

    Extinction-specific mixins take priority; the trailing Photometry mixins add
    ``plot_max_signal_over_trials`` / ``plot_mean_signal_over_trials`` (and the
    ``_repeated_measures_anova`` / ``_cs_effect_pvalue`` / ``_annotate_cs_significance``
    helpers they rely on) without overriding any existing extinction methods.
    """


class HabituationAnalyzer(HabituationPreprocessingMixin, HabituationStatsMixin, HabituationPlottingMixin,
                          PhotometryStatsMixin, PhotometryPlottingMixin):
    """Habituation-phase analyzer.

    Habituation-specific mixins take priority; the trailing Photometry mixins add
    ``plot_max_signal_over_trials`` / ``plot_mean_signal_over_trials`` (and the
    helper methods they rely on) without overriding any existing habituation methods.
    """
