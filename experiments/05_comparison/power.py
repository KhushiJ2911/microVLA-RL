"""Compute the Stage 1 A7 power sensitivity and cost estimate."""
from math import exp, gamma, sqrt

from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import t


SEEDS, STARTS = 5, 400
DF = SEEDS - 1
DISCORDANCE = .20
ALPHAS = {"main": .05 / 3}
CHI_NORMALIZER = 2**(1 - DF / 2) / gamma(DF / 2)


def detection_power(effect_pp, sd_pp, alpha, shared_fraction=0.):
    """Use the conditional seed SD and optionally add common fresh-lock error.

    shared_fraction scales q/N. A shared normal start effect adds variance to
    the mean across seeds and cancels out of the seed sample variance.
    """
    seed_se = sd_pp / sqrt(SEEDS)
    shared_variance = shared_fraction * DISCORDANCE / STARTS * 100**2
    mean_se = sqrt(seed_se**2 + shared_variance)
    cutoff = t.isf(alpha / 2, DF) * seed_se / mean_se
    noncentrality = effect_pp / mean_se
    # Condition on the chi-distributed denominator. The two normal tails stay
    # finite even where the noncentral t implementation fails at large effects.
    def weighted_tails(radius):
        threshold = cutoff * radius / sqrt(DF)
        tails = ndtr(noncentrality - threshold) + ndtr(-noncentrality - threshold)
        return CHI_NORMALIZER * radius**(DF - 1) * exp(-radius**2 / 2) * tails

    probability, _ = quad(weighted_tails, 0., float("inf"), epsabs=1e-12, epsrel=1e-12)
    return min(1., max(0., probability))


def power_table():
    return [dict(sd_pp=sd, shared_fraction=shared, family=family, alpha=alpha,
                 null_rejection=detection_power(0, sd, alpha, shared),
                 power_at_4pp=detection_power(4, sd, alpha, shared),
                 mde_80_pp=brentq(lambda effect: detection_power(effect, sd, alpha, shared) - .8, 0., 100.))
            for shared in (0., .5, 1.) for sd in (2, 3, 4, 5) for family, alpha in ALPHAS.items()]


def stage_cost(recap_variants):
    if recap_variants not in (0, 1, 2):
        raise ValueError("A7 cost scenarios cover zero to two surviving shaped RECAP variants")
    eval_rate, collect_rate, fit_rate = .00056, .00069, .13
    pilot_methods, rates = 5, 3
    pool, practice, full_practice = 1600, 100, 200
    final_arms = 1 + SEEDS * (2 + recap_variants)
    practice_arms = 1 + 2 + 2 * recap_variants
    # The two shaped variants' remaining gates are pending. Budget their complete
    # pilot and allow a late gate failure after all five analysis fits and practice.
    pilot_arms = 1 + 4 + (4 + 2) * rates
    analysis_methods = 4
    analysis_practice_arms = 1 + analysis_methods + 2
    counts = {
        "pilot_pool": (pool, collect_rate),
        "pilot_lr_fits": (pilot_methods * rates, fit_rate),
        "pilot_zero_step_exports": (pilot_methods, fit_rate),
        "pilot_practice": (pilot_arms * full_practice, eval_rate),
        "sampler_parity": (2 * full_practice, eval_rate),
        "action_gate_recording": (full_practice, collect_rate),
        "analysis_pools": (SEEDS * pool, collect_rate),
        "analysis_fits": (SEEDS * analysis_methods, fit_rate),
        "analysis_practice": (SEEDS * analysis_practice_arms * practice, eval_rate),
        "final_test": (final_arms * STARTS, eval_rate),
    }
    items = {name: dict(count=count, rate_usd=rate, usd=count * rate) for name, (count, rate) in counts.items()}
    subtotal = sum(item["usd"] for item in items.values())
    # Ten seconds per rendered episode, as in A2. Pilot rendering is needed for all
    # starts to retain any failure. Rates use 2 CPUs and 3/6 GiB for pool/final work.
    recording = 10 / 3600 * (pool * (2 * .0473 + 3 * .008) + 40 * final_arms * (2 * .0473 + 6 * .008))
    overhead, cpu_tests_cap = 1.3, .50
    early_savings = (analysis_methods - 2 - recap_variants) * SEEDS * fit_rate
    early_savings += (analysis_practice_arms - practice_arms) * SEEDS * practice * eval_rate
    return dict(recap_variants_in_final=recap_variants, final_arms=final_arms, pilot_practice_arms=pilot_arms,
                analysis_practice_arms=analysis_practice_arms, items=items, subtotal_usd=subtotal,
                video_allowance_before_overhead_usd=recording, overhead_factor=overhead, cpu_tests_cap_usd=cpu_tests_cap,
                total_usd=(subtotal + recording) * overhead + cpu_tests_cap,
                total_usd_if_excluded_before_seed_fits=(subtotal + recording - early_savings) * overhead + cpu_tests_cap)


def report():
    return dict(seeds=SEEDS, df=DF, starts=STARTS, discordance=DISCORDANCE,
                power=power_table(), cost=[stage_cost(n) for n in (0, 1, 2)])
