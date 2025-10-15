# How To Use LTNtorch

This guide provides practical instructions for using LTNtorch (Logic Tensor Networks for PyTorch) to solve machine learning problems with logical reasoning.

## Table of Contents
- [Quick Start](#quick-start)
- [Basic Concepts](#basic-concepts)
- [Common Tasks](#common-tasks)
- [Advanced Usage](#advanced-usage)
- [Troubleshooting](#troubleshooting)

## Quick Start

Here's a minimal example to get you started with LTNtorch in under 5 minutes:

```python
import torch
import ltn

# 1. Create some data
data = torch.rand((100, 2))  # 100 points in 2D space

# 2. Define a predicate (a learnable model that outputs truth values)
class SimpleModel(torch.nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.layer = torch.nn.Linear(2, 1)
        self.sigmoid = torch.nn.Sigmoid()
    
    def forward(self, x):
        return self.sigmoid(self.layer(x))

# 3. Ground the predicate in LTN
P = ltn.Predicate(SimpleModel())

# 4. Create LTN variables from your data
x = ltn.Variable('x', data)

# 5. Define logical operators
Forall = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=2), quantifier='f')

# 6. Evaluate a logical formula
formula_result = Forall(x, P(x))  # "For all x, P(x) is true"
print(f"Satisfaction level: {formula_result.value}")
```

## Basic Concepts

### 1. Constants and Variables

**Constants** represent individual data points:
```python
# Non-trainable constant (fixed data point)
c = ltn.Constant(torch.tensor([1.0, 2.0, 3.0]))

# Trainable constant (learnable embedding)
c_trainable = ltn.Constant(torch.tensor([1.0, 2.0, 3.0]), trainable=True)
```

**Variables** represent collections of individuals:
```python
# Variable with multiple individuals
x = ltn.Variable('x', torch.tensor([[1.0, 2.0],
                                     [3.0, 4.0],
                                     [5.0, 6.0]]))
print(x.shape())  # torch.Size([3, 2]) - 3 individuals with 2 features each
```

### 2. Predicates

Predicates are functions that return truth values (values between 0 and 1):

```python
# Option 1: Using a PyTorch model (for learnable predicates)
class MyPredicate(torch.nn.Module):
    def __init__(self):
        super(MyPredicate, self).__init__()
        self.fc = torch.nn.Linear(2, 1)
        self.sigmoid = torch.nn.Sigmoid()
    
    def forward(self, x):
        return self.sigmoid(self.fc(x))

P = ltn.Predicate(MyPredicate())

# Option 2: Using a lambda function (for simple, non-learnable predicates)
P_simple = ltn.Predicate(func=lambda x: torch.sigmoid(torch.sum(x, dim=1, keepdim=True)))
```

### 3. Logical Connectives

Connectives implement fuzzy logic operators:

```python
# Import connectives
Not = ltn.Connective(ltn.fuzzy_ops.NotStandard())
And = ltn.Connective(ltn.fuzzy_ops.AndProd())
Or = ltn.Connective(ltn.fuzzy_ops.OrProbSum())
Implies = ltn.Connective(ltn.fuzzy_ops.ImpliesReichenbach())

# Use them in formulas
x = ltn.Variable('x', torch.rand((10, 2)))
y = ltn.Variable('y', torch.rand((10, 2)))

result_not = Not(P(x))
result_and = And(P(x), P(y))
result_or = Or(P(x), P(y))
result_implies = Implies(P(x), P(y))
```

### 4. Quantifiers

Quantifiers aggregate truth values over variables:

```python
# Universal quantifier (for all)
Forall = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=2), quantifier='f')

# Existential quantifier (there exists)
Exists = ltn.Quantifier(ltn.fuzzy_ops.AggregPMean(p=5), quantifier='e')

# Usage
x = ltn.Variable('x', torch.rand((10, 2)))
forall_result = Forall(x, P(x))  # "For all x, P(x)"
exists_result = Exists(x, P(x))   # "There exists x such that P(x)"
```

## Common Tasks

### Task 1: Binary Classification

```python
import torch
import ltn

# Create dataset
data = torch.rand((100, 2))
labels = torch.randint(0, 2, (100,)).bool()

# Define predicate
class BinaryClassifier(torch.nn.Module):
    def __init__(self):
        super(BinaryClassifier, self).__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(2, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 1),
            torch.nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.net(x)

A = ltn.Predicate(BinaryClassifier())

# Define operators
Not = ltn.Connective(ltn.fuzzy_ops.NotStandard())
Forall = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=2), quantifier='f')
SatAgg = ltn.fuzzy_ops.SatAgg()

# Training loop
optimizer = torch.optim.Adam(A.parameters(), lr=0.001)

for epoch in range(100):
    optimizer.zero_grad()
    
    # Ground variables with data
    x_positive = ltn.Variable('x_pos', data[labels])
    x_negative = ltn.Variable('x_neg', data[~labels])
    
    # Define knowledge base
    sat = SatAgg(
        Forall(x_positive, A(x_positive)),      # "All positive examples satisfy A"
        Forall(x_negative, Not(A(x_negative)))  # "All negative examples satisfy NOT A"
    )
    
    # Loss is 1 - satisfaction
    loss = 1.0 - sat
    loss.backward()
    optimizer.step()
    
    if epoch % 20 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}, Sat: {sat.item():.4f}")
```

### Task 2: Multi-Label Classification

```python
import torch
import ltn

# Sample data
data = torch.rand((100, 2))

# Define model class for predicates
class ClassifierModel(torch.nn.Module):
    def __init__(self):
        super(ClassifierModel, self).__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(2, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 1),
            torch.nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.net(x)

# Define multiple predicates for different classes
A = ltn.Predicate(ClassifierModel())  # Predicate for class A
B = ltn.Predicate(ClassifierModel())  # Predicate for class B
C = ltn.Predicate(ClassifierModel())  # Predicate for class C

# Define operators
And = ltn.Connective(ltn.fuzzy_ops.AndProd())
Or = ltn.Connective(ltn.fuzzy_ops.OrProbSum())
Not = ltn.Connective(ltn.fuzzy_ops.NotStandard())
Forall = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=2), quantifier='f')
SatAgg = ltn.fuzzy_ops.SatAgg()

# Knowledge base with constraints
x = ltn.Variable('x', data)

# Each example must belong to at least one class
at_least_one = Forall(x, Or(A(x), Or(B(x), C(x))))

# Add other constraints as needed
sat = SatAgg(at_least_one)
```

### Task 3: Regression

```python
import torch
import ltn

# Sample data
input_data = torch.rand((100, 2))
target_data = torch.rand((100, 1))

# Define a function (outputs continuous values)
class RegressionFunction(torch.nn.Module):
    def __init__(self):
        super(RegressionFunction, self).__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(2, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 1)
        )
    
    def forward(self, x):
        return self.net(x)

f = ltn.Function(RegressionFunction())

# Define equality predicate (measures similarity between predictions and targets)
# Using keepdim=True to ensure consistent shapes for all tensor operations
# Expected: x is output from f(x) with shape [n, 1], y is target with shape [n, 1]
Eq = ltn.Predicate(func=lambda x, y: torch.exp(-torch.norm(x - y, dim=-1, keepdim=True)))

# Use diagonal aggregation to pair inputs with outputs
Forall = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=2), quantifier='f')

# Training
x = ltn.Variable('x', input_data)
y = ltn.Variable('y', target_data)

# Use diag to pair corresponding samples element-wise
# This modifies the variables so that only paired (x[i], y[i]) combinations are computed,
# instead of all possible (x[i], y[j]) combinations
ltn.diag(x, y)

# Formula: "For all paired (x, y), f(x) equals y"
sat = Forall([x, y], Eq(f(x), y))
```

### Task 4: Using Prior Knowledge

```python
import torch
import ltn

# Example: Adding transitivity constraint
# If P(x, y) and P(y, z), then P(x, z)

# Sample data for entities
data_x = torch.rand((10, 2))
data_y = torch.rand((10, 2))
data_z = torch.rand((10, 2))

# Define a relation model (binary predicate)
class RelationModel(torch.nn.Module):
    def __init__(self):
        super(RelationModel, self).__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(4, 16),  # Concatenated input size
            torch.nn.ReLU(),
            torch.nn.Linear(16, 1),
            torch.nn.Sigmoid()
        )
    
    def forward(self, x, y):
        # Concatenate the two inputs
        combined = torch.cat([x, y], dim=-1)
        return self.net(combined)

P = ltn.Predicate(RelationModel())

x = ltn.Variable('x', data_x)
y = ltn.Variable('y', data_y)
z = ltn.Variable('z', data_z)

And = ltn.Connective(ltn.fuzzy_ops.AndProd())
Implies = ltn.Connective(ltn.fuzzy_ops.ImpliesReichenbach())
Forall = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=2), quantifier='f')

# Transitivity axiom: For all x, y, z: P(x,y) ∧ P(y,z) → P(x,z)
transitivity = Forall(
    [x, y, z],
    Implies(
        And(P(x, y), P(y, z)),
        P(x, z)
    )
)
```

## Advanced Usage

### Broadcasting

LTNtorch automatically broadcasts variables to compute all combinations:

```python
x = ltn.Variable('x', torch.rand((2, 3)))  # 2 individuals, 3 features each
y = ltn.Variable('y', torch.rand((4, 3)))  # 4 individuals, 3 features each

# P(x, y) computes all 2x4=8 combinations
result = P(x, y)
print(result.shape())  # torch.Size([2, 4]) - first dim for x, second for y
```

### Diagonal Quantification

Use `ltn.diag()` to pair variables element-wise instead of computing all combinations:

```python
x = ltn.Variable('x', torch.rand((10, 2)))
y = ltn.Variable('y', torch.rand((10, 2)))

# Without diag: computes 10x10=100 combinations
result_all = P(x, y)
print(result_all.shape())  # torch.Size([10, 10])

# With diag: computes only 10 paired evaluations
ltn.diag(x, y)
result_diag = P(x, y)
print(result_diag.shape())  # torch.Size([10])

# Don't forget to reset
ltn.undiag(x, y)
```

### Custom Fuzzy Operators

You can define custom fuzzy operators:

```python
class CustomAnd:
    def __init__(self):
        pass
    
    def __call__(self, x, y):
        # Custom implementation of fuzzy AND
        return torch.min(x, y)

And = ltn.Connective(CustomAnd())
```

### Aggregation Operators

Different aggregation operators for quantifiers:

```python
# Mean aggregation
Forall_mean = ltn.Quantifier(ltn.fuzzy_ops.AggregMean(), quantifier='f')

# pMean aggregation (more stable)
Forall_pmean = ltn.Quantifier(ltn.fuzzy_ops.AggregPMean(p=2), quantifier='f')

# pMeanError aggregation (best for training)
Forall_pmean_error = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=2), quantifier='f')

# Min aggregation (strict)
Forall_min = ltn.Quantifier(ltn.fuzzy_ops.AggregMin(), quantifier='f')
```

## Troubleshooting

### Problem: Low satisfaction levels during training

**Solution**: Try different aggregation operators or adjust the `p` parameter:
```python
# Instead of:
Forall = ltn.Quantifier(ltn.fuzzy_ops.AggregPMean(p=2), quantifier='f')

# Try:
Forall = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=2), quantifier='f')
# or adjust p (higher p makes it more strict)
Forall = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=5), quantifier='f')
```

### Problem: Broadcasting produces unexpected shapes

**Solution**: Check the shapes of your variables and use `.shape()` to debug:
```python
x = ltn.Variable('x', data_x)
y = ltn.Variable('y', data_y)

result = P(x, y)
print(f"x shape: {x.shape()}")
print(f"y shape: {y.shape()}")
print(f"result shape: {result.shape()}")
print(f"free variables: {result.free_vars}")
```

### Problem: Gradient vanishing during training

**Solution**: 
1. Use appropriate aggregation operators (e.g., `AggregPMeanError`)
2. Adjust learning rate
3. Use gradient clipping:
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

### Problem: Model not learning from logical constraints

**Solution**:
1. Check that your loss is `1 - satisfaction`
2. Ensure all predicates/functions are trainable (use PyTorch models)
3. Verify that your knowledge base is not trivially satisfied
4. Print satisfaction levels to monitor:
```python
print(f"Sat level: {sat.item():.4f}")
```

### Problem: Out of memory errors

**Solution**:
1. Use batching for large datasets
2. Use `ltn.diag()` to avoid computing all combinations
3. Reduce batch size or number of individuals

## Further Resources

- **Tutorials**: Check the `tutorials/` directory for detailed walkthroughs
- **Examples**: See `examples/` for complete working examples
- **Documentation**: Visit the [official documentation](https://tommasocarraro.github.io/LTNtorch/)
- **Paper**: Read the [Logic Tensor Networks paper](https://arxiv.org/abs/2012.13635)

## Quick Reference

### Key Classes
- `ltn.Constant`: Individual data point
- `ltn.Variable`: Collection of individuals
- `ltn.Predicate`: Truth-valued function
- `ltn.Function`: Function returning individuals
- `ltn.Connective`: Logical operator (AND, OR, NOT, etc.)
- `ltn.Quantifier`: Universal (∀) or existential (∃) quantifier

### Common Operators
```python
Not = ltn.Connective(ltn.fuzzy_ops.NotStandard())
And = ltn.Connective(ltn.fuzzy_ops.AndProd())
Or = ltn.Connective(ltn.fuzzy_ops.OrProbSum())
Implies = ltn.Connective(ltn.fuzzy_ops.ImpliesReichenbach())
Forall = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=2), quantifier='f')
Exists = ltn.Quantifier(ltn.fuzzy_ops.AggregPMean(p=5), quantifier='e')
SatAgg = ltn.fuzzy_ops.SatAgg()
```

### Typical Training Loop
```python
optimizer = torch.optim.Adam(predicate.parameters(), lr=0.001)

for epoch in range(num_epochs):
    optimizer.zero_grad()
    
    # Ground variables with current batch
    x = ltn.Variable('x', batch_data)
    
    # Evaluate knowledge base
    sat = SatAgg(
        Forall(x, P(x)),
        # ... more axioms
    )
    
    # Maximize satisfaction = minimize (1 - sat)
    loss = 1.0 - sat
    loss.backward()
    optimizer.step()
```

---

**Happy learning with LTNtorch! 🎓🔥**
