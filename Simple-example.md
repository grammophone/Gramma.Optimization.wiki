Here is a simple optimization example. `ScalarFunction` is a function from Vector to double, `VectorFunction` is function from `Vector` to `Vector`. 

```cs
ScalarFunction f = // Goal function..
  x => 0.5 * ((x[0] - 0.5).Squared() + (x[1] - 0.8).Squared());
 
// Gradient of the goal function.
// Shows implicit conversion from double[] to Vector.
VectorFunction df = // Gradient of the goal function.
  x => new double[] { x[0] - 0.5, x[1] - 0.8 };
 
int constraintsCount = 1;
 
Func<int, ScalarFunction> fc = // Constraints fc(i)(x) <= 0 
  i =>
    x =>
      x[0];
 
// Gradients of the constraints.
// Implicit conversion from double[] to Vector again.
Func<int, VectorFunction> dfc = 
  i =>
    x =>
      new double[] { 1, 0 };
 
 
var options = // Solver options.
  new ConjugateGradient.LineSearchConstrainedMinimizeOptions
  {
    DualityGap = 1e-7,
    BarrierScaleFactor = 10.0,
    BarrierInitialScale = 100.0
  };
 
// Initial point.
var w0 = new Vector(new double[] { -5, 1 });
 
// Solution certificate. 
// Contains the optimum point found and the Lagrange multipliers.
var certificate = ConjugateGradient.LineSearchConstrainedMinimize(
  f,
  df,
  w0,
  constraintsCount,
  fc,
  dfc,
  options);
 
// Should we trust the solution?
// Let us form the Lagrange dual problem, 
// the infimum g of the Lagrangian L over x,
// then compare the primal goal at the optimum found
// against g at the lagrange multipliers vector λ found.
// The difference should bebelow the specified duality gap.
var constraintsRange = Enumerable.Range(0, constraintsCount);
 
Func<Vector, Vector, double> L = // The Lagrangian.
  (x, λ) =>
    f(x) + constraintsRange.Sum(i => λ[i] * fc(i)(x));
 
ScalarFunction g = // g is the infimum of L over x.
  λ =>
    L(new double[] { 0.5 - λ[0], 0.8 }, λ);
 
var dualityGap = f(certificate.Optimum) - g(certificate.λ);
 
Assert.IsTrue(
  dualityGap < options.DualityGap, 
  "Duality gap too big.");
 
// What we expect.
Vector we = new double[] { 0.0, 0.8 };
 
Assert.IsTrue(
  (we - certificate.Optimum).Norm2 < ε, 
  "Solution should have been [0.0 0.8].");
```