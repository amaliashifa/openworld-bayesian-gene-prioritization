"""Extended simulation study for the JSA revision.

Addresses reviewer points 2-4: independent replications, a misspecified
data-generating process, prior sensitivity and empirical-Bayes estimation,
relaxation of conditional independence, uncertainty for all metrics, and
multiplicity-corrected paired tests.

All data are synthetic. Each replication builds its own ontology, knowledge
base and patients from its own seed, so replications are statistically
independent. Run: python3 sim2.py [n_reps] [n_patients]
"""
import numpy as np, math, json, sys
from collections import defaultdict
from math import comb

# ----------------------------------------------------------------- config
CFG = dict(
    T=3000, ND=2000, G=6000, NF=40,
    n_bg=250,            # background genes per patient
    lam_noise=2.0,       # mean number of unrelated terms
    p_imp=0.30,          # share of terms recorded less specifically
    p_novel=0.15,        # share of patients whose causal gene is unannotated
    eta=0.20,            # noise-mixture weight assumed by the scoring model
    pi_novel=0.15,       # open-world prior assumed by the scoring model
    kb_freq_sd=0.40,     # log-normal perturbation of annotated frequencies
    n_hidden=5,          # true features missing from the knowledge base
    mc_novel=300,        # Monte Carlo draws for the novel-disease likelihood
    temper=1.0,          # exponent on the phenotype log-LR (1 = independence)
)
METHODS = ['Genotype only', 'Resnik similarity only', 'Phenotype LR only',
           'Heuristic average', 'Bayesian closed-world', 'Bayesian open-world']
BAYES = ['Bayesian closed-world', 'Bayesian open-world']


def logit(x):
    x = np.clip(x, 1e-4, 1 - 1e-4)
    return np.log(x / (1 - x))


class World:
    """One independent synthetic world: ontology, diseases, calibration model."""

    def __init__(self, seed, cfg=None, misspecified=False):
        self.cfg = dict(CFG, **(cfg or {}))
        self.mis = misspecified
        self.rng = np.random.default_rng(seed)
        self._ontology()
        self._diseases()
        self._information_content()
        self._calibrate()

    # ---------------------------------------------------------- ontology
    def _ontology(self):
        rng, T = self.rng, self.cfg['T']
        parent = np.full(T, -1); depth = np.zeros(T, int)
        for t in range(1, T):
            cand = rng.integers(0, t, size=3)
            p = cand[np.argmin(depth[cand])] if rng.random() < 0.35 else cand[0]
            parent[t] = p; depth[t] = depth[p] + 1
        anc = [None] * T
        for t in range(T):
            a = {t}; x = parent[t]
            while x != -1:
                a.add(x); x = parent[x]
            anc[t] = frozenset(a)
        desc = defaultdict(list)
        for t in range(T):
            for a in anc[t]:
                desc[a].append(t)
        self.parent, self.depth, self.anc, self.desc = parent, depth, anc, desc

    # ---------------------------------------------------- disease knowledge
    def _diseases(self):
        rng, c = self.rng, self.cfg
        ND, depth, desc = c['ND'], self.depth, self.desc
        eligible = np.where(depth >= 3)[0]
        roots = [t for t in range(c['T']) if 2 <= depth[t] <= 3 and len(desc[t]) >= 25]
        roots = list(rng.choice(roots, size=min(c['NF'], len(roots)), replace=False))
        pools = [np.array([x for x in desc[r] if depth[x] >= 3]) for r in roots]
        self.dis_terms, self.dis_freq, self.dis_mode = [], [], []
        self.true_terms, self.true_freq, self.dis_fam = [], [], []
        for d in range(ND):
            fam = int(rng.integers(0, len(roots))); pool = pools[fam]
            k = int(rng.integers(5, 16)); n_f = int(round(0.85 * k))
            tf = list(rng.choice(pool, size=min(n_f, len(pool)), replace=False))
            tr = [x for x in rng.choice(eligible, size=k, replace=False) if x not in tf]
            terms = np.array(tf + tr[:max(0, k - len(tf))])
            freqs = np.clip(rng.beta(1.5, 2.0, size=len(terms)), 0.05, 1.0)
            hidden = [x for x in rng.choice(pool, size=c['n_hidden']) if x not in terms]
            self.true_terms.append(np.concatenate([terms, np.array(hidden, dtype=int)]))
            self.true_freq.append(np.concatenate(
                [freqs, np.clip(rng.beta(1.5, 2.0, size=len(hidden)), .05, 1)]))
            kb = np.clip(freqs * np.exp(rng.normal(0, c['kb_freq_sd'], size=len(freqs))), 0.05, 1.0)
            self.dis_terms.append(terms); self.dis_freq.append(kb); self.dis_fam.append(fam)
            self.dis_mode.append('AR' if rng.random() < 0.5 else 'AD')
        self.pools, self.roots = pools, roots

    def _information_content(self):
        c = self.cfg; ND, T = c['ND'], c['T']
        count = np.zeros(T)
        for d in range(ND):
            covered = set()
            for t in self.dis_terms[d]:
                covered |= self.anc[t]
            for t in covered:
                count[t] += 1
        self.p_term = (count + 1) / (ND + 1)
        self.IC = -np.log(self.p_term)
        self.closure = []
        for d in range(ND):
            miss = defaultdict(lambda: 1.0)
            for t, f in zip(self.dis_terms[d], self.dis_freq[d]):
                for a in self.anc[t]:
                    miss[a] *= (1 - f)
            self.closure.append({a: 1 - m for a, m in miss.items()})
        self.dis_anc_sets = [[self.anc[t] for t in self.dis_terms[d]] for d in range(ND)]

    # ------------------------------------------- variant score calibration
    def _path_scores(self, n):
        if self.mis:   # generator differs from the Beta(6,2) family
            m = self.rng.random(n) < 0.3
            return np.where(m, self.rng.beta(2.5, 2.0, size=n), self.rng.beta(8, 1.5, size=n))
        return self.rng.beta(6, 2, size=n)

    def _benign_scores(self, n):
        if self.mis:
            m = self.rng.random(n) < 0.25   # more deleterious-looking decoys
            return np.where(m, self.rng.beta(4.5, 2.0, size=n), self.rng.beta(1.2, 5.0, size=n))
        m = self.rng.random(n) < 0.15
        return np.where(m, self.rng.beta(5, 2.5, size=n), self.rng.beta(1.5, 6, size=n))

    def _calibrate(self):
        """Logistic calibration on an independent labelled set.

        Under misspecification the calibration set is drawn from the
        well-specified family while patients are generated from the other
        one, so the fitted calibration is systematically wrong.
        """
        rng = self.rng
        if self.mis:
            cp = rng.beta(6, 2, size=2000)
            m = rng.random(20000) < 0.15
            cb = np.where(m, rng.beta(5, 2.5, size=20000), rng.beta(1.5, 6, size=20000))
        else:
            cp, cb = self._path_scores(2000), self._benign_scores(20000)
        X = np.concatenate([logit(cp), logit(cb)])
        Y = np.concatenate([np.ones(2000), np.zeros(20000)])
        w0, w1 = 0.0, 1.0
        for _ in range(3000):
            pr = 1 / (1 + np.exp(-(w0 + w1 * X)))
            w0 -= 0.5 * np.mean(pr - Y); w1 -= 0.5 * np.mean((pr - Y) * X)
        self.w0, self.w1 = w0, w1
        self.prior_odds_cal = 2000 / 20000

    # ------------------------------------------------------------ scoring
    def var_loglr(self, s):
        return (self.w0 + self.w1 * logit(s)) - math.log(self.prior_odds_cal)

    def gene_geno(self, scores, mode):
        s = sorted(scores, reverse=True)
        if mode == 'AR':
            if len(s) >= 2:
                return self.var_loglr(s[0]) + self.var_loglr(s[1]), (s[0] + s[1]) / 2
            return self.var_loglr(s[0]) + math.log(0.05), s[0] / 2
        return self.var_loglr(s[0]), s[0]

    def pheno_loglr(self, query, d):
        eta = self.cfg['eta']; cl = self.closure[d]
        ann = dict(zip(self.dis_terms[d], self.dis_freq[d]))
        s = 0.0
        for q in query:
            if q in cl:
                pd = cl[q]
            else:
                pd = 0.0
                for a in self.anc[q]:
                    if a in ann:
                        pd = max(pd, ann[a] * self.p_term[q] / self.p_term[a])
            s += math.log((1 - eta) * pd / self.p_term[q] + eta)
        return s * self.cfg['temper']

    def novel_loglr(self, query):
        n = self.cfg['mc_novel']
        ds = self.rng.choice(self.cfg['ND'], size=n, replace=False)
        v = np.array([self.pheno_loglr(query, int(x)) for x in ds])
        m = v.max()
        return float(m + math.log(np.mean(np.exp(v - m))))

    def resnik_bma(self, query, d):
        tot = 0.0
        for q in query:
            aq = self.anc[q]; best = 0.0
            for A in self.dis_anc_sets[d]:
                common = aq & A
                if common:
                    best = max(best, max(self.IC[c] for c in common))
            tot += best
        return tot / len(query)

    # ----------------------------------------------------------- patients
    def simulate_patient(self, d):
        """Generate one patient.

        Well-specified mode: features independent Bernoulli at their true
        frequency, uniform noise terms.
        Misspecified mode: a shared latent severity factor makes features
        positively correlated (violating conditional independence), and noise
        terms are drawn from a single phenotypic family so that they look
        clinically plausible rather than random.
        """
        rng, c = self.rng, self.cfg
        q = []
        if self.mis:
            z = rng.normal()   # latent severity shared by all features
            for t, f in zip(self.true_terms[d], self.true_freq[d]):
                thr = 1 / (1 + np.exp(-(logit(f) + 1.2 * z)))
                if rng.random() < thr:
                    q.append(int(t))
        else:
            for t, f in zip(self.true_terms[d], self.true_freq[d]):
                if rng.random() < f:
                    q.append(int(t))
        if not q:
            q.append(int(rng.choice(self.true_terms[d])))
        q = [self._imprecise(t) for t in q]
        n_noise = rng.poisson(c['lam_noise'])
        if self.mis and n_noise:
            pool = self.pools[int(rng.integers(0, len(self.pools)))]
            q += [int(x) for x in rng.choice(pool, size=n_noise)]
        else:
            q += [int(x) for x in rng.integers(1, c['T'], size=n_noise)]
        q = list(dict.fromkeys(q))
        bg = rng.choice(np.setdiff1d(np.arange(c['G']), [d]), size=c['n_bg'], replace=False)
        genes = {d: list(self._path_scores(2 if self.dis_mode[d] == 'AR' else 1))}
        for g in bg:
            genes[int(g)] = list(self._benign_scores(2 if rng.random() < 0.10 else 1))
        return q, genes

    def _imprecise(self, t):
        if self.rng.random() < self.cfg['p_imp']:
            for _ in range(int(self.rng.integers(1, 3))):
                if self.parent[t] > 0:
                    t = self.parent[t]
        return int(t)

    # --------------------------------------------------------- evaluation
    def score_patient(self, d, q, genes, novel, pi_grid=()):
        names = list(genes.keys()); idx = names.index(d)
        sc = {m: [] for m in METHODS}; parts = []
        raw, gr = [], []
        ND = self.cfg['ND']
        for g in names:
            known = (g < ND) and not (novel and g == d)
            if known:
                mode = self.dis_mode[g]; plr = self.pheno_loglr(q, g); sim = self.resnik_bma(q, g)
            else:
                mode = 'AD'; plr = None; sim = 0.0
            glr, graw = self.gene_geno(genes[g], mode)
            closed = plr if plr is not None else len(q) * math.log(self.cfg['eta'])
            sc['Genotype only'].append(glr)
            sc['Resnik similarity only'].append(sim + 1e-6 * graw)
            sc['Phenotype LR only'].append(closed + 1e-6 * graw)
            sc['Bayesian closed-world'].append(closed + glr)
            parts.append((plr, glr))
            raw.append(sim); gr.append(max(genes[g]))
        raw = np.array(raw); rawn = (raw - raw.min()) / (raw.max() - raw.min() + 1e-12)
        sc['Heuristic average'] = list(0.5 * rawn + 0.5 * np.array(gr))
        kf = np.array([p is not None for p, _ in parts])
        Na, Nu = int(kf.sum()), int((~kf).sum())
        nl = self.novel_loglr(q)

        def open_world(pi):
            lpa = math.log(max(1 - pi, 1e-300) / max(Na, 1))
            lpu = math.log(pi / max(Nu, 1)) if pi > 0 else -1e300
            return [(lpa + p + g) if p is not None else (lpu + nl + g) for p, g in parts]

        sc['Bayesian open-world'] = open_world(self.cfg['pi_novel'])
        ranks, post = {}, {}
        for m in METHODS:
            v = np.array(sc[m], dtype=float)
            ranks[m] = int(1 + np.sum(v > v[idx]) + 0.5 * (np.sum(v == v[idx]) - 1))
        for m in BAYES:
            lp = np.array(sc[m], dtype=float); lp -= lp.max()
            pp = np.exp(lp) / np.exp(lp).sum(); top = int(np.argmax(pp))
            post[m] = (float(pp[top]), bool(top == idx), float(pp[idx]))
        grid = {}
        for pi in pi_grid:
            v = np.array(open_world(pi), dtype=float)
            r = int(1 + np.sum(v > v[idx]) + 0.5 * (np.sum(v == v[idx]) - 1))
            lp = v - v.max(); pp = np.exp(lp) / np.exp(lp).sum(); top = int(np.argmax(pp))
            grid[pi] = (r, float(pp[top]), bool(top == idx))
        return ranks, post, grid


# --------------------------------------------------------------- metrics
def metrics(r):
    r = np.asarray(r, dtype=float)
    return dict(top1=float(np.mean(r <= 1)), top3=float(np.mean(r <= 3)),
                top10=float(np.mean(r <= 10)), mrr=float(np.mean(1 / r)))


def calib_stats(pairs, nbins=5):
    """ECE, Brier score, and the calibration intercept/slope of a logistic
    recalibration of the top candidate's posterior probability."""
    p = np.array([a for a, _ in pairs]); y = np.array([float(b) for _, b in pairs])
    ece, bins_out = 0.0, []
    edges = np.linspace(0, 1, nbins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (p > lo) & (p <= hi)
        if sel.sum():
            bins_out.append(dict(lo=float(lo), hi=float(hi), n=int(sel.sum()),
                                 conf=float(p[sel].mean()), acc=float(y[sel].mean())))
            ece += sel.sum() / len(p) * abs(p[sel].mean() - y[sel].mean())
    x = logit(p); a, b = 0.0, 1.0
    for _ in range(4000):
        pr = 1 / (1 + np.exp(-(a + b * x)))
        a -= 0.3 * np.mean(pr - y); b -= 0.3 * np.mean((pr - y) * x)
    return dict(ece=float(ece), brier=float(np.mean((p - y) ** 2)),
                cal_intercept=float(a), cal_slope=float(b), bins=bins_out)


def mcnemar(a_hit, b_hit):
    b = int(np.sum(a_hit & ~b_hit)); c = int(np.sum(~a_hit & b_hit)); n = b + c
    k = min(b, c)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return b, c, p


def holm(pvals):
    """Holm-Bonferroni adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1]); m = len(items); out = {}; run = 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p)); out[k] = run
    return out


def boot_ci(x, f=np.mean, B=2000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x, dtype=float)
    bs = [f(rng.choice(x, size=len(x))) for _ in range(B)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def paired_ci(a, b, B=2000, seed=0):
    """Bootstrap CI of the paired difference a - b (proportions)."""
    rng = np.random.default_rng(seed); a = np.asarray(a, float); b = np.asarray(b, float)
    n = len(a); d = []
    for _ in range(B):
        i = rng.integers(0, n, size=n); d.append(a[i].mean() - b[i].mean())
    return float(a.mean() - b.mean()), [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


# ----------------------------------------------------------- experiments
PI_GRID = (0.0, 0.05, 0.10, 0.15, 0.25, 0.40)


_WORLDS = {}


def get_world(seed, cfg=None, mis=False):
    """Worlds are cached by seed so that a sweep over one parameter reuses the
    same ontology, knowledge base and calibration, making the comparison paired.
    Parameters that only affect scoring or patient generation are overwritten
    on the cached world."""
    key = (seed, mis)
    if key not in _WORLDS:
        _WORLDS[key] = World(seed, None, misspecified=mis)
    w = _WORLDS[key]
    w.cfg = dict(CFG, **(cfg or {}))
    return w


def run_replication(seed, n_pat, cfg=None, mis=False, pi_grid=(), want_patient_level=False):
    w = get_world(seed, cfg, mis)
    rng = np.random.default_rng(seed + 10 ** 6)
    ranks = {m: [] for m in METHODS}; post = {m: [] for m in BAYES}
    grid = {pi: {'rank': [], 'post': []} for pi in pi_grid}
    novel_flag = []
    for _ in range(n_pat):
        d = int(rng.integers(0, w.cfg['ND']))
        novel = rng.random() < w.cfg['p_novel']
        q, genes = w.simulate_patient(d)
        r, p, g = w.score_patient(d, q, genes, novel, pi_grid)
        for m in METHODS:
            ranks[m].append(r[m])
        for m in BAYES:
            post[m].append((p[m][0], p[m][1]))
        for pi in pi_grid:
            grid[pi]['rank'].append(g[pi][0]); grid[pi]['post'].append((g[pi][1], g[pi][2]))
        novel_flag.append(novel)
    out = dict(metrics={m: metrics(ranks[m]) for m in METHODS},
               calib={m: calib_stats(post[m]) for m in BAYES},
               n_novel=int(np.sum(novel_flag)))
    fl = np.array(novel_flag)
    out['known'] = {m: metrics(np.array(ranks[m])[~fl]) for m in METHODS}
    out['novel'] = {m: metrics(np.array(ranks[m])[fl]) for m in METHODS}
    if pi_grid:
        out['grid'] = {str(pi): dict(metrics(grid[pi]['rank']),
                                     novel_top10=float(np.mean(np.array(grid[pi]['rank'])[fl] <= 10)),
                                     **{k: v for k, v in calib_stats(grid[pi]['post']).items() if k != 'bins'})
                       for pi in pi_grid}
    if want_patient_level:
        out['_ranks'] = {m: list(map(int, ranks[m])) for m in METHODS}
        out['_post'] = {m: post[m] for m in BAYES}
        out['_novel'] = [bool(x) for x in novel_flag]
    return out


def empirical_bayes_pi(seed, n_train=300):
    """Estimate pi_n from a labelled training cohort, as a practitioner would:
    the share of solved cases whose causal gene was absent from the knowledge
    base at the time of analysis."""
    w = get_world(seed)
    rng = np.random.default_rng(seed + 7)
    k = sum(1 for _ in range(n_train) if rng.random() < w.cfg['p_novel'])
    phat = k / n_train
    se = math.sqrt(phat * (1 - phat) / n_train)
    return phat, [max(0.0, phat - 1.96 * se), phat + 1.96 * se]


def main(R=20, N=500):
    res = {'config': {k: v for k, v in CFG.items()}, 'R': R, 'N': N}

    # --- A. independent replications, well specified
    reps = [run_replication(1000 + i, N, want_patient_level=True, pi_grid=PI_GRID)
            for i in range(R)]
    res['reps'] = [{k: v for k, v in r.items() if not k.startswith('_')} for r in reps]

    def agg(path):
        out = {}
        for m in METHODS:
            vals = {}
            for metric in ['top1', 'top3', 'top10', 'mrr']:
                v = np.array([r[path][m][metric] for r in reps])
                vals[metric] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)),
                                    lo=float(v.mean() - 1.96 * v.std(ddof=1) / math.sqrt(R)),
                                    hi=float(v.mean() + 1.96 * v.std(ddof=1) / math.sqrt(R)),
                                    min=float(v.min()), max=float(v.max()))
            out[m] = vals
        return out
    res['agg_main'] = agg('metrics'); res['agg_known'] = agg('known'); res['agg_novel'] = agg('novel')
    res['agg_calib'] = {m: {k: dict(
        mean=float(np.mean([r['calib'][m][k] for r in reps])),
        sd=float(np.std([r['calib'][m][k] for r in reps], ddof=1)))
        for k in ['ece', 'brier', 'cal_intercept', 'cal_slope']} for m in BAYES}

    # --- B. paired tests pooled over all replications (Holm-corrected)
    pooled_ranks = {m: np.concatenate([np.array(r['_ranks'][m]) for r in reps]) for m in METHODS}
    pooled_post = {m: [p for r in reps for p in r['_post'][m]] for m in BAYES}
    pooled_novel = np.concatenate([np.array(r['_novel'], dtype=bool) for r in reps])
    hits = {k: {m: pooled_ranks[m] <= k for m in METHODS} for k in (1, 10)}
    pairs = [('Bayesian closed-world', 'Phenotype LR only'),
             ('Bayesian closed-world', 'Resnik similarity only'),
             ('Bayesian closed-world', 'Heuristic average'),
             ('Bayesian open-world', 'Bayesian closed-world'),
             ('Bayesian open-world', 'Heuristic average'),
             ('Bayesian open-world', 'Genotype only')]
    raw, detail = {}, {}
    for k in (1, 10):
        for a, b in pairs:
            key = f'{a} vs {b} @top{k}'
            bb, cc, p = mcnemar(hits[k][a], hits[k][b])
            diff, ci = paired_ci(hits[k][a], hits[k][b], seed=k)
            raw[key] = p
            detail[key] = dict(a_only=bb, b_only=cc, p_raw=p, diff=diff, diff_ci=ci)
    adj = holm(raw)
    for key in detail:
        detail[key]['p_holm'] = adj[key]
    res['tests'] = detail
    res['tests_note'] = ('Holm-Bonferroni over the family of %d paired comparisons, '
                         'pooled over %d replications (%d patients).' % (len(raw), R, R * N))
    res['pooled_n'] = int(len(pooled_novel))
    res['pooled_metrics'] = {m: metrics(pooled_ranks[m]) for m in METHODS}
    res['pooled_metric_ci'] = {m: {k: boot_ci(pooled_ranks[m] <= int(k[3:]), seed=1)
                                   for k in ['top1', 'top3', 'top10']} for m in METHODS}
    res['pooled_mrr_ci'] = {m: boot_ci(1 / pooled_ranks[m].astype(float), seed=2) for m in METHODS}
    res['pooled_known'] = {m: metrics(pooled_ranks[m][~pooled_novel]) for m in METHODS}
    res['pooled_novel'] = {m: metrics(pooled_ranks[m][pooled_novel]) for m in METHODS}
    res['pooled_novel_n'] = int(pooled_novel.sum())
    res['pooled_calib'] = {m: calib_stats(pooled_post[m]) for m in BAYES}
    # ECE is sensitive to the binning choice, so report several bin counts
    res['ece_bins'] = {m: {str(nb): calib_stats(pooled_post[m], nbins=nb)['ece']
                           for nb in (5, 10, 20)} for m in BAYES}
    res['cum'] = {m: {str(k): float(np.mean(pooled_ranks[m] <= k)) for k in range(1, 21)}
                  for m in METHODS}
    res['calib_ci'] = {m: dict(
        ece=boot_ci(np.arange(len(pooled_post[m])),
                    f=lambda idx, mm=m: calib_stats([pooled_post[mm][int(i)] for i in idx])['ece'],
                    B=300, seed=3),
        brier=boot_ci(np.array([(a - float(b)) ** 2 for a, b in pooled_post[m]]), seed=4))
        for m in BAYES}

    # --- C. misspecified data-generating process
    mreps = [run_replication(5000 + i, N, mis=True, want_patient_level=True)
             for i in range(max(5, R // 2))]
    res['mis'] = {m: {metric: dict(
        mean=float(np.mean([r['metrics'][m][metric] for r in mreps])),
        sd=float(np.std([r['metrics'][m][metric] for r in mreps], ddof=1)))
        for metric in ['top1', 'top3', 'top10', 'mrr']} for m in METHODS}
    res['mis_novel'] = {m: dict(mean=float(np.mean([r['novel'][m]['top10'] for r in mreps])),
                                sd=float(np.std([r['novel'][m]['top10'] for r in mreps], ddof=1)))
                        for m in METHODS}
    res['mis_calib'] = {m: {k: dict(
        mean=float(np.mean([r['calib'][m][k] for r in mreps])),
        sd=float(np.std([r['calib'][m][k] for r in mreps], ddof=1)))
        for k in ['ece', 'brier', 'cal_intercept', 'cal_slope']} for m in BAYES}
    res['mis_R'] = len(mreps)
    mis_post = {m: [p for r in mreps for p in r['_post'][m]] for m in BAYES}
    res['mis_calib_bins'] = {m: calib_stats(mis_post[m])['bins'] for m in BAYES}
    mis_ranks = {m: np.concatenate([np.array(r['_ranks'][m]) for r in mreps]) for m in METHODS}
    mis_novel = np.concatenate([np.array(r['_novel'], dtype=bool) for r in mreps])
    res['mis_pooled'] = {m: metrics(mis_ranks[m]) for m in METHODS}
    res['mis_pooled_novel'] = {m: metrics(mis_ranks[m][mis_novel]) for m in METHODS}
    mh = {k: {m: mis_ranks[m] <= k for m in METHODS} for k in (1, 10)}
    mraw, mdet = {}, {}
    for k in (1, 10):
        for a, b in pairs:
            key = f'{a} vs {b} @top{k}'
            bb, cc, p = mcnemar(mh[k][a], mh[k][b])
            diff, ci = paired_ci(mh[k][a], mh[k][b], seed=k + 50)
            mraw[key] = p
            mdet[key] = dict(a_only=bb, b_only=cc, p_raw=p, diff=diff, diff_ci=ci)
    madj = holm(mraw)
    for key in mdet:
        mdet[key]['p_holm'] = madj[key]
    res['mis_tests'] = mdet

    # --- D. prior sensitivity (pooled over replications) + empirical Bayes
    res['prior_grid'] = {str(pi): {k: dict(
        mean=float(np.mean([r['grid'][str(pi)][k] for r in reps])),
        sd=float(np.std([r['grid'][str(pi)][k] for r in reps], ddof=1)))
        for k in ['top1', 'top10', 'novel_top10', 'ece', 'brier']} for pi in PI_GRID}
    phat, ci = empirical_bayes_pi(1000)
    res['empirical_bayes_pi'] = dict(estimate=phat, ci95=ci, n_train=300, truth=CFG['p_novel'])

    # --- E. relaxing conditional independence (tempering the phenotype LR)
    temper = {}
    for tau in [0.5, 0.75, 1.0]:
        tr = [run_replication(1000 + i, N, cfg=dict(temper=tau)) for i in range(5)]
        temper[str(tau)] = {m: dict(
            top1=float(np.mean([r['metrics'][m]['top1'] for r in tr])),
            top10=float(np.mean([r['metrics'][m]['top10'] for r in tr])))
            for m in BAYES + ['Phenotype LR only']}
        temper[str(tau)]['ece'] = {m: float(np.mean([r['calib'][m]['ece'] for r in tr])) for m in BAYES}
    res['temper'] = temper

    # --- F. noise and imprecision robustness (replicated)
    rob = {}
    for lam in [0, 2, 4, 6, 8]:
        tr = [run_replication(1000 + i, 300, cfg=dict(lam_noise=float(lam))) for i in range(5)]
        rob[str(lam)] = {m: dict(mean=float(np.mean([r['metrics'][m]['top1'] for r in tr])),
                                 sd=float(np.std([r['metrics'][m]['top1'] for r in tr], ddof=1)))
                         for m in METHODS}
    res['noise'] = rob
    imp = {}
    for pi_ in [0.0, 0.3, 0.6]:
        tr = [run_replication(1000 + i, 300, cfg=dict(p_imp=pi_)) for i in range(5)]
        imp[str(pi_)] = {m: dict(mean=float(np.mean([r['metrics'][m]['top1'] for r in tr])),
                                 sd=float(np.std([r['metrics'][m]['top1'] for r in tr], ddof=1)))
                         for m in METHODS}
    res['imprecision'] = imp
    json.dump(res, open('results2.json', 'w'), indent=1)
    return res


if __name__ == '__main__':
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    r = main(R, N)
    print('--- main (mean over %d reps, %d patients each)' % (R, N))
    for m in METHODS:
        a = r['agg_main'][m]
        print(f"{m:26s} top1 {a['top1']['mean']*100:5.1f} (sd {a['top1']['sd']*100:4.1f})  "
              f"top10 {a['top10']['mean']*100:5.1f}  novel10 {r['agg_novel'][m]['top10']['mean']*100:5.1f}")
    print('calib', {m: {k: round(v['mean'], 3) for k, v in d.items()} for m, d in r['agg_calib'].items()})
    print('--- misspecified')
    for m in METHODS:
        print(f"{m:26s} top1 {r['mis'][m]['top1']['mean']*100:5.1f}  "
              f"top10 {r['mis'][m]['top10']['mean']*100:5.1f}  novel10 {r['mis_novel'][m]['mean']*100:5.1f}")
    print('mis calib', {m: round(d['ece']['mean'], 3) for m, d in r['mis_calib'].items()})
    print('--- prior grid'); [print(' ', pi, {k: round(v['mean'], 3) for k, v in d.items()}) for pi, d in r['prior_grid'].items()]
    print('--- EB pi', r['empirical_bayes_pi'])
    print('--- temper', json.dumps(r['temper'], indent=0)[:600])
    print('--- tests'); [print(' ', k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}) for k, v in r['tests'].items()]
