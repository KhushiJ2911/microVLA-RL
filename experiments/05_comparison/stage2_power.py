"""Stage 2 sensitivity at the first Holm threshold, with shared-start error."""
from math import exp, gamma, sqrt

from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import t


ALPHA, DF, SEEDS = .05 / 6, 4, 5
SIZES, Q, TAU, SHARED = (400, 800, 1600), (.10, .20, .30), (0, 1, 2, 3.8, 5), (0., .5, 1.)
FINAL_STARTS, FINAL_ARMS, ONLINE = 800, 46, 6
PRACTICE_RATE, FINAL_RATE = .1426, .1906  # 2 CPU and 6 or 12 GiB, respectively


def power(effect, n, q, tau, shared):
    start_variance = 100**2 * q / n
    independent = tau**2 + (1 - shared) * start_variance
    mean_sd = sqrt(independent / SEEDS + shared * start_variance)
    critical = t.isf(ALPHA / 2, DF) * sqrt(independent / SEEDS) / mean_sd
    noncentrality = effect / mean_sd
    normalizer = 2**(1 - DF / 2) / gamma(DF / 2)

    def density(radius):
        threshold = critical * radius / sqrt(DF)
        return (normalizer * radius**(DF - 1) * exp(-radius**2 / 2)
                * (ndtr(noncentrality - threshold) + ndtr(-noncentrality - threshold)))

    return min(1., max(0., quad(density, 0, float("inf"), epsabs=1e-10)[0]))


def costs(n):
    result = []
    record = .00069 * 1.3
    shared_round1 = (SEEDS + 1) * 800 * record  # One recording per sampler per seed, including pilot.
    evaluate = .00056 * 1.3
    l4 = .000288 * 1.3
    pilot_practice = (3 * ONLINE + 2) * 200
    sampler_and_zero = (2 + 1 + ONLINE) * 200
    seed_practice = SEEDS * (3 + 1 + 3 + ONLINE) * 100  # flagged arm gate, then full practice
    for seconds in (910, 1800):
        final_eval = FINAL_ARMS * n * evaluate * FINAL_RATE / PRACTICE_RATE
        per_method = dict(round1_collection_usd=0., round2_collection_usd=8 * 800 * record,
                          online_fits_usd=16 * seconds * l4,
                          practice_usd=1300 * evaluate, zero_export_usd=600 * l4,
                          final_eval_usd=5 * n * evaluate * FINAL_RATE / PRACTICE_RATE,
                          final_video_usd=5 * 40 * 10 * FINAL_RATE / 3600 * 1.3,
                          hold_audit_usd=(1300 * PRACTICE_RATE + 5 * n * FINAL_RATE) * 2 / 3600 * 1.3)
        items = dict(preflight_usd=1., practice_gate_recording_usd=200 * record,
                     zero_export_usd=ONLINE * per_method["zero_export_usd"],
                     sampler_and_zero_practice_usd=sampler_and_zero * evaluate,
                     shared_euler_round1_usd=shared_round1, shared_flow_round1_usd=shared_round1,
                     round2_collection_usd=ONLINE * per_method["round2_collection_usd"],
                     online_fits_usd=ONLINE * per_method["online_fits_usd"], pilot_practice_usd=pilot_practice * evaluate,
                     recap_dense_fits_at_cap_usd=5 * 3600 * l4, seed_practice_usd=seed_practice * evaluate,
                     final_eval_usd=final_eval,
                     final_video_usd=FINAL_ARMS * 40 * 10 * FINAL_RATE / 3600 * 1.3,
                     hold_audit_usd=((sampler_and_zero + pilot_practice + seed_practice) * PRACTICE_RATE
                                     + FINAL_ARMS * n * FINAL_RATE) * 2 / 3600 * 1.3)
        result.append(dict(l4_seconds_per_round=seconds, starts=n, final_episodes=FINAL_ARMS * n,
                           total_usd=sum(items.values()), per_added_method_usd=sum(per_method.values()),
                           per_added_method=per_method,
                           added_methods_by_name_usd=dict(dsrl=sum(per_method.values()) + items["shared_euler_round1_usd"],
                                                         expo=sum(per_method.values()), expo_ft=sum(per_method.values()),
                                                         ppo_dense=sum(per_method.values())),
                           additional_methods_usd=items["shared_euler_round1_usd"] + 4 * sum(per_method.values()),
                           round1_sharing_savings_usd=(ONLINE - 2) * shared_round1,
                           expo_10pct_slower_final_usd=.2 * per_method["final_eval_usd"], **items))
    return result


def report():
    rows = []
    for n in SIZES:
        for q in Q:
            for tau in TAU:
                for shared in SHARED:
                    null = power(0, n, q, tau, shared)
                    mde = 0. if null >= .8 else brentq(lambda effect: power(effect, n, q, tau, shared) - .8, 0, 100)
                    rows.append(dict(n=n, q=q, tau_pp=tau, shared_fraction=shared, null_rejection=null,
                                     power_at_4pp=power(4, n, q, tau, shared), mde_80_pp=mde,
                                     degenerate_seed_variance=tau == 0 and shared == 1))
    planning = [row for row in rows if row["n"] == FINAL_STARTS and row["q"] == .20
                and row["shared_fraction"] == 0. and row["tau_pp"] in (1, 2)]
    return dict(seeds=SEEDS, df=DF, alpha=ALPHA, final_starts=FINAL_STARTS, final_arms=FINAL_ARMS,
                final_mde=planning, power=rows,
                cost=[entry for n in SIZES for entry in costs(n)])
