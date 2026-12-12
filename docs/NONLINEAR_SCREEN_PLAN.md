# Small nonlinear follow-up: declared training-only screen

6 October 2026. Written before running this experiment.

The nine linear configurations per component did not pass the declared
training-actor regression screen. The next bounded experiment tests whether a
small nonlinear classifier can improve that trade-off using the same frozen
features. It does not fine-tune the encoders or change application architecture.

- Voice and face: one hidden layer of 32 ReLU units, softmax output, Adam,
  learning rate 0.001, batch size 128, maximum 600 epochs, seed 20261006.
- L2 penalty alpha in 1.0 and 10.0; each with unweighted, balanced, and the same
  square-root-balanced weights with 1.5 sadness multiplier. Six trials per
  modality, declared in advance. No additional configuration search in this run.
- Three GroupKFold folds on the original 49 modality-training actors. Fit the
  scaler and calculate class weights only on the fitting side of each fold.
  Use float64 throughout. No random example-level validation split or early
  stopping: training-loss convergence controls stopping. Reject configurations
  that reach the iteration limit without convergence.
- Use exactly the previous provisional regression screen and selection rule.
  Save out-of-fold predictions for every converged trial, including failures.
- Read only training feature files. Do not score outer validation or final test
  during this screen. If no candidate passes, record the failure and stop this
  classifier search; do not relax the screen or cherry-pick validation results.
- Fusion training is deferred until modality candidates satisfy their research
  checks. No application weights are activated by this experiment.

This is the small nonlinear comparison already proposed in the betterment plan.
It cannot prove that all nonlinear models or the feature encoders have reached
their limits. It provides evidence about this specific bounded experiment.

Implementation uses the installed scikit-learn 1.7.2 weighted MLP interface,
verified locally. See the official [MLPClassifier documentation](https://scikit-learn.org/1.7/modules/generated/sklearn.neural_network.MLPClassifier.html).
