# USMOEA

**Uncertainty-Aware Surrogate-Assisted Multiobjective Evolutionary Algorithm**

MATLAB implementation for real-valued multiobjective optimization with a limited budget of exact evaluations. USMOEA penalizes uncertain predictions during reproduction and uses predictive dispersion to guide sequential batch selection. An optional probe tests whether a set of variables can share a value. Every probe counts against the evaluation budget.

This repository accompanies *An Uncertainty-Aware Surrogate-Assisted Multiobjective Evolutionary Algorithm with Variable Group Search and Pareto-Guided Batch Infill* by Jie-Yi Su, Kai-Dong Luo, Rui-Chen Wang and Chen Zhong.

The [R3 solver](src/USM_ConfigurableR3.m) adds an adaptive confidence guard, batch selection controls and constrained optimization (USMOEA-C). See [the R3 examples](#adaptive-guard-and-usmoea-c) after setup. The original benchmark entry point remains available.

## Quick start

1. Install MATLAB and obtain [PlatEMO 4.17](https://github.com/BIMK/PlatEMO/releases) separately. The development environment used MATLAB R2026a. For the supplied examples, install Statistics and Machine Learning Toolbox for the PlatEMO routines that use it.
2. Clone this repository and open its root directory in MATLAB. Use a fresh MATLAB session if an older copy of USMOEA is on the path.
3. Pass the directory containing `platemo.m` to the setup function. The setup changes the path for the current session.

```matlab
setup_usmoea('/path/to/PlatEMO')
out = demo_usmoea('DTLZ4', 20, 1, 600);
disp([out.evaluations, out.IGDplus, out.HV])
scatter3(out.objectives(:,1), out.objectives(:,2), out.objectives(:,3))
xlabel('f_1')
ylabel('f_2')
zlabel('f_3')
```

The arguments are problem name, decision dimension, random seed and exact evaluation budget. The benchmark example uses three objectives and a population of 50. It returns the final population and calls PlatEMO for IGD+ and hypervolume. The examples keep observations in memory and do not save files.

Run the checks after setup.

```matlab
test_usmoea
test_usmoea_r3
```

The checks cover repeatability with a fixed seed, a partial last batch, decision bounds, finite objectives, benchmark controls, guard scaling and feasibility of the constrained AUV front.

## Adaptive guard and USMOEA-C

Run these examples from the repository root after calling `setup_usmoea`.

```matlab
cfg = struct('adaptiveGuard',true,'tauE',0.25);
adaptive = demo_usmoea_r3('DTLZ4',1,cfg,600);
plot(adaptive.lambdaHistory)
xlabel('Batch')
ylabel('Guard strength')

route = demo_auv_constrained(1);
disp([route.clearanceMeters, route.maxTurnDegrees, route.maxPitchDegrees])
```

The [R3 benchmark example](examples/demo_usmoea_r3.m) takes a problem name, seed, options structure and evaluation budget (greater than 100). It uses three objectives, 20 variables and 50 individuals. For direct use, construct `USM_ConfigurableR3('parameter',{cfg},'save',0,'outputFcn',@(~,~)[])`.

| R3 option | Default | Effect when enabled |
| --- | --- | --- |
| `adaptiveGuard` | `false` | Scale the reproduction guard by the current leave-one-out (LOO) error |
| `equalWeights` | `false` | Give equal weight to the components at each level of the batch score |
| `frozenCoverage` | `false` | Keep the coverage set fixed within each batch |
| `unshiftedEscape` | `false` | Compute escape probabilities around the original predictive mean |
| `useConstraints` | `false` | Model aggregate constraint violation and prioritize predicted feasibility |

For finite LOO error, the adaptive guard multiplies the base strength by `min(1, sqrt(max(LOO,0))/max(tauE,1e-6))`. The default `tauE` is 0.25. Setting `useGuard` to `false` disables the guard. Inspect `adaptive.looHistory` alongside `adaptive.lambdaHistory` to see how the strength changes across batches.

The [USMOEA-C example](examples/demo_auv_constrained.m) sets `useConstraints=true` and `useGroupSearch=false`. Its [analytical AUV model](problems/UnderwaterRobotPathPlanningConstrained.m) requires at least 35 m of obstacle clearance along every segment, a maximum turn of 45° and an absolute pitch of at most 35°. The example filters all 600 evaluations using the three measured constraints, removes duplicate objective vectors and returns the feasible nondominated front. If no route is feasible, the front is empty. The original `demo_auv` applies its clearance screen after nondominated sorting.

## Running the solver directly

```matlab
rng(1,'twister')
problem = WFG4('M',3,'D',20,'N',50,'maxFE',600);
solver = UncertaintyAwareSurrogateMOEA('save',0,'outputFcn',@(~,~)[]);
solver.Solve(problem);
population = solver.result{end,2};
F = population.objs;
X = population.decs;
```

The optional PlatEMO parameter cell uses the following order.

| Parameter | Default | Meaning |
| --- | ---: | --- |
| `initSize` | 100 | Latin hypercube sample size, bounded by the population size and remaining budget |
| `batchSize` | 5 | Maximum number of new designs per batch |
| `candidateMultiplier` | 20 | Multiplier for the direct offspring pool |
| `ridge` | 1e-6 | Regularization for the kernel systems |
| `seed` | `[]` | Empty preserves the caller's random stream. A number resets it inside the solver |

For example, pass `'parameter',{100,5,20,1e-6,[]}` to the constructor. For paired runs, set the seed before creating the problem and leave the internal seed empty.

## Implementation map

| File in [src](src/) | Role |
| --- | --- |
| [UncertaintyAwareSurrogateMOEA.m](src/UncertaintyAwareSurrogateMOEA.m) | Main solver, archive management and guarded reproduction |
| [USM_GroupSearch.m](src/USM_GroupSearch.m) | Response profiles, permutation checks and shared-value refinement |
| [USM_PredictEnsemble.m](src/USM_PredictEnsemble.m) | Correlation-weighted scaling, two Matérn kernels and an optional cubic radial basis model, with leave-one-out weighting |
| [USM_SelectInfill.m](src/USM_SelectInfill.m) | Sequential coverage updates, escape scoring and a final-slot lower confidence bound for batches of at least two |
| [USM_EnvironmentalSelection.m](src/USM_EnvironmentalSelection.m) | Nondominated sorting and crowding-distance selection |
| [USM_Configurable.m](src/USM_Configurable.m) | Factor controls and probe diagnostics for the supplementary experiments |
| [USM_ConfigurableR3.m](src/USM_ConfigurableR3.m) | Adaptive guard, batch scoring controls and USMOEA-C |

For the original benchmark controls, replace the solver class with `USM_NoGroupSearch`, `USM_NoPareto`, `USM_NoUncertainty` or `USM_NSGAII_Baseline`. The single-model control disables both uncertainty rules. The NSGA-II baseline accepts only an optional seed and uses whole generations.

### Separating the selection rules

Pass one options structure as `USM_Configurable('parameter',{cfg},'save',0,'outputFcn',@(~,~)[])`. The configurable implementation is for mechanism studies. The main benchmark entry point remains `UncertaintyAwareSurrogateMOEA`.

| Configuration | MATLAB options |
| --- | --- |
| Full | `struct()` |
| Single | `struct('useEnsemble',false,'useGuard',false,'useInfillUnc',false)` |
| Ensemble | `struct('useGuard',false,'useInfillUnc',false)` |
| Guard | `struct('useInfillUnc',false)` |
| Infill | `struct('useGuard',false)` |
| No grouping | `struct('useGroupSearch',false)` |
| Frozen coverage | `struct('freeze',true)` |
| Unshifted escape | `struct('center',true)` |

The sensitivity controls are `batchSize`, `maxTrain`, `lambda0` and `kappa0`, with defaults 5, 260, 0.30 and 0.75. The fields `GroupTriggered` and `GroupProbeFEs` distinguish an accepted transfer from the cost of testing for one.

## Underwater path-planning example

```matlab
route = demo_auv(1);
alternative = demo_auv(1,struct('useGroupSearch',false));
safeObjectives = route.objectives(route.meetsMargin,:);
```

The [analytical AUV problem](problems/UnderwaterRobotPathPlanning.m) uses ten intermediate waypoints and two objectives. The [logger](problems/AUV_Tracked.m) stores every evaluated design. The example extracts distinct nondominated objective vectors from the complete archive before checking the minimum distance between each path segment and each spherical obstacle. Clearance is in meters. The 35 m margin is a separate screening rule. The analytical environment is for numerical research and does not certify a route for vehicle deployment.

## Reproducibility

For strict numerical checks, launch MATLAB with the option `-singleCompThread`. Use the same MATLAB version, problem, seed and evaluation budget. A different numerical thread configuration can change floating-point computations and subsequent selections in an adaptive search. Record both the number of independent runs executed concurrently and the thread setting when comparing solver times.

- Main benchmarks use DTLZ1–7 and WFG1–9 with three objectives, 10, 20 or 30 variables, 50 individuals and a nominal budget of 600 evaluations. Use 20 independent runs per setting. The original benchmark files do not establish a common seed pairing across methods.
- The five-configuration ablation uses 20 variables and seeds 1–20 on WFG2, WFG4, WFG6, WFG8, DTLZ4, DTLZ6 and DTLZ7. For each configuration, reset the same seed before constructing the problem.
- The AUV example uses 20 variables, two objectives, 50 individuals and 600 evaluations. For cross-method indicators, pool the relevant histories to construct a common empirical reference front. A single run cannot reproduce a pooled reference front.
- The distribution contains source, examples and tests. Experiment outputs, saved populations, figures and the manuscript are excluded.

## Citation and license

Use [CITATION.cff](CITATION.cff) to cite the software and record the commit used in your study. Please also acknowledge PlatEMO and cite its platform paper.

Tian Y, Cheng R, Zhang X, Jin Y. [PlatEMO: A MATLAB platform for evolutionary multi-objective optimization](https://doi.org/10.1109/MCI.2017.2742868). IEEE Computational Intelligence Magazine. 2017, 12(4), 73–87.

The USMOEA code is released under the [Apache License 2.0](LICENSE). [PlatEMO](https://github.com/BIMK/PlatEMO) and MATLAB are external dependencies governed by their respective terms.
