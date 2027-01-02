# The Tensy language

A tensor has an element type and a set of named axes. Each operation
specifies which axes to match, which to vary independently and which
to reduce. In this example each query receives a weighted average of
nearby observations.

```tensy
# Average the values y, giving more weight to points x close to each query.
smooth(x[n d], y[n], at[m d], width) → [m]
    dist = for m n: sum{d} (at - x)^2
    w    = softmax{n}(-dist / width)
    w *n y
```

The observations `x` and queries `at` share a coordinate axis `d`.
The squared distance sums over `d`, leaving a table `[m n]`. Softmax
normalizes the weights over observations `n` for each query `m`. The
contraction `w *n y` then produces one value per query. These operations
refer to axes by name regardless of memory layout.

## Indices and lengths

An index is the name of a dimension. A tensor uses each of its indices once, and
`x.i` is its length along `i`.

| Write | Meaning |
| --- | --- |
| `x.i` | how many entries `x` has along `i`, an integer known when compiling |
| `i` | the position along `i`, inside `for i:` or a loop over `i` |
| `for i < 3:` | goes through the positions 0, 1 and 2 |
| `x[i<3 d]` | in a signature or a type: `i` always has 3 entries |

Each tensor has its own lengths. Two signals `x[p]` and `y[p]` can have
64 and 32 entries in the same function. An operation that aligns their
positions, such as `x + y` or `x *p y`, requires `x.p == y.p`. Reducing
each signal separately, as in `mean{p} x + mean{p} y`, imposes no such
requirement.

`for i:` finds its length itself, in the tensors that it reads along `i`. If it reads none,
it looks at every variable that has an index `i` by then, and they all have to be equally
long.

```tensy
shifted(x[t d]) = for t: x[t=t + 1]

causal(x[t d]) = for t, t' < x.t: t' ≤ t
```

`shifted` reads `x` in an order of its own, but gives as many results as `x` has. In
`causal` nothing has an index `t'`, so it needs a limit. Write one also for any other
length, or if two variables differ. It can be any integer known when compiling, such as
`x.p // 2` or an `int` parameter passed with `--static`.

```tensy
ramp(n : int) = for i < n: i / n

halve(x[p]) = mean{r} for q < x.p // 2, r < 2: x[p=2 * q + r]
```

The `<` belongs to the name in front of it, and a comma comes before the next
limit, as in `for t, k < 3:`.

A limit that Tensy finds itself is bad style, since it hides the ones that matter.
`tensy fmt --lint` reports it, and `tensy fmt -w --fix` leaves it out of all the files that
you name. The program stays the same.

A line such as `eps = 1e-5` at the top of a file holds for that file.

### Using other files

Put the name of the file in front of its functions and types. The file has to be in
the same folder, and you don't need to import it. Its constants stay its own.

```tensy
misfit(p : spiral.Net, x[b d], y[b]) = mse(spiral.net(x, p), y)

fit(p : spiral.Net, x[b d], y[b]) → spiral.Net
    q, m, v = fold step < 300 with q = p, m = 0, v = 0:
        g         = grad{p}(misfit)(q, x, y)
        a, m', v' = muon.adam(g, m, v)
        q - 0.01 * a, m', v'
    q
```

Names of the same file and of the [standard library](../examples/stdlib.tensy) need no
file in front. Your own `softmax` comes before the library's, but only in your file:
`attn` keeps using the one it was written with. You can still call the other one as
`stdlib.softmax`. Two files can define the same name, so a name doesn't have to
repeat its file: `unet.loss` and `vae.loss` say enough.

Commands follow the same rule. `tensy hlo --fn loss examples/flow.tensy` compiles
the `loss` of that file, and `--fn muon.adam` a function of a file that it uses.

### What an index means

Short names need an explanation. An `index` block gives one for each letter of a
file. An editor shows it when you hover over the letter, or over a function or
array that uses it. It also says which operations use the index, even inside the
functions that are called, or that the index is only passed along.

```tensy
index
    b    : Batch     # example in the batch
    p    : Position  # place along the signal
    c c0 : Channel   # feature
    k                # output class

brightest(x[b p c]) → [b c] = max{p} x
```

`p'` and `p"` share the entry of `p`. The part after the colon is a tag, such as
`Channel`. You choose the tags, and an index can do without one. Tags help calls
to [match indices](#functions) and change nothing else. Two indices with the same
tag are still different indices.

## Combining tensors

Elementwise operators match indices by name. One side must have every index of
the other, and the smaller side repeats.

```tensy
center(x[n d]) = x - mean{n} x
```

If neither side has every index, say that you want all pairs.

```tensy
outer(x[i], y[j]) = for i j: x * y
```

| Write | Result |
| --- | --- |
| `for i j: x` | one entry per pair, with `i` and `j` readable as positions |
| `x *d y` | every product of entries of `x` and `y`, summed over `d` |
| `x *{h c} y` | the same over two indices |
| `sum{i j} x` | `sum`, `prod`, `mean`, `max`, `min`, `any` or `all` over one or more indices |
| `argmax{i} x` | the first position of the largest entry. `argmin` finds the smallest |
| `argsort{i} x` | positions in ascending order. Ties keep their order |

Unlike `x * y`, a contraction needs no `for`, even if neither side has every
index. If `x[i d]` and `y[d k]` share only `d`, `x *d y` is short for
`for i k: sum{d} x * y`. Indices that both sides have still match.

A reduction takes the whole product after it. So `sum{i} x * y + 1` adds 1
to the sum of `x * y`. Put a space after the brace.

A reduction works on whole tensors, so `mean{i} (x - mean{i} x)^2` is the variance.
To use the position `i` in it, add a `for`, as in `sum{i} for i: i * x`.

The indices of a function's result come from its body. A declared result such
as `→ [m]` must list exactly those. A function that returns several values lists
a type for each, as in `→ [m], [n d]int`.

Inside Tensy, the order of the indices never matters. Python gets arrays whose
axes have an order but no names, so a function that it calls has to declare every
result with two or more indices. Then no change of the body can swap two axes.

## Listing entries

`[d: a, b]` is a tensor with the entries `a` and `b` along `d`. With more names, the
brackets go one level deeper for each, and the first name is the outermost.

```tensy
corners() = [i d: [0, 0], [3, 0], [0, 4]]

quarter_turn(v[n d]) = [d: -v[d=1], v[d=0]]

edge_score(patch[h w]) = patch *{h w} [h w:
    [ 0, -1,  0],
    [-1,  5, -1],
    [ 0, -1,  0],
]
```

The number of items sets the length of each axis. In `edge_score` the kernel
has length 3 along both `h` and `w`, so the contraction requires
`patch.h == 3` and `patch.w == 3`.

An item can be any expression, including a tensor or a record. If it has the index `d`
already, all its entries along `d` join the list. So brackets stack tensors, put them end to
end, or both.

| With `x[p c]` and `y[p c]` | Result |
| --- | --- |
| `[i: x, y]` | stacked along a new index `i` |
| `[c: x, y]` | end to end along `c`, with `x.c + y.c` channels |
| `[p: 0, x, 0]` | `x` with a zero on each side |
| `[r c: [x, 0], [0, y]]` | a block matrix, if `x` and `y` have the index `r` too |

The other indices combine as with `+`, so one item must have every index of the others.
If the tensors use different names for the same index, rename one, as in
`[c: x, y{c' → c}]`.

To take a tensor apart, write the same brackets on the left of `=`:

```tensy
det(m[r c]) → float
    [r c: [a, b], [c', d]] = m
    a * d - b * c'
```

Each name gets one entry, with the other indices that the tensor has, so `[j: q, k, v] = z` is
short for `q, k, v = z[j=0], z[j=1], z[j=2]`. The names set the length too. Here `m.r` and `m.c` have to be 2.

## Selecting and rearranging

| Write | Result |
| --- | --- |
| `x[i=0]` | one entry along `i`, so `i` is gone |
| `x[i=pick]` | an entry for each value of `pick`, with the indices of `pick` |
| `x[h=a w=b]` | both at once, one entry per pair of positions |
| `x{i → j}` | the same tensor with `i` called `j` |
| `x{(h w) → e}` | `h` and `w` joined into one index, with `w` moving fastest |
| `x{e → (h w<4)}` | the reverse. All but one of the new indices need a length |
| `x{i j → j i}` | several renames at once, paired by their order. This one swaps two names |
| `x{t[5:10]}` | the entries 5 to 9 along `t` |
| `x{t[5:10] → s}` | the same, with `t` called `s` |

Positions outside the range read the nearest entry. Mask them if you want
another value there. It is an error if all the positions are known to be
outside, or if the index is empty. An input of type `&i` may only hold positions
along `i`, which [the caller checks](#what-a-call-checks).

Leave out an end of a slice to start at the first entry or stop after the last one, and
count from the back with `z.t`:

```tensy
next_token(z[t word], text[t]&word) = mean{t} xent(z{t[:z.t - 1]}, text{t[1:]})
```

Both slices need the same number of entries, which the compiler checks. The ends are
integers known when compiling, from 0 to `z.t`. A start that depends on data works
with a selection such as `for s < 3: x[t=start + s]`. A step does too, as in
`for s < x.t // 2: x[t=2 * s]`.

```tensy
diagonal(m[i j]) = for i: m[j=i]

blur(x[p], k[u])
    r   = k.u // 2
    win = for p u: x[p=p + u - r] if 0 ≤ p + u - r < x.p else 0
    win *u k
```

`&i` is the type of a position along `i`. Results of `argmax{i}` and
`argsort{i}` have it, and so do parameters such as token numbers. It can only
select along `i`. A coordinate, as in `m[j=i]` above, is a plain integer and can
select along any index. So is the result of arithmetic on a position, but
`if` and `max` of positions still give a position.

```tensy
lookup(table[word dim], text[t]&word) = table[word=text]
```

A position only fits an array that is as long along `i` as the one that it was found in.
So `x[t=argmax{t} x{t[1:]}]` is an error, because the slice starts one entry later. Add the
start to make it a plain integer:

```tensy
largest_after_first(x[t]) = x[t=1 + argmax{t} x{t[1:]}]
```

If several parameters have an index `i`, `&i` needs them to be equally long. Otherwise
write whose positions they are, as in `&x.i`.

An index can also occur only as `&i`. Then it has the name of the index that the
caller's positions belong to. Below, the result of `votes` has the index `class`. Positions
don't say how many there could be, so that number is a parameter.

```tensy
count(x[n]&i, most : int) → [i] = for i < most: sum{n} (x == i)

votes(label[n]&class, classes : int) → [class] = count(label, classes) / label.n
```

## Functions

A call matches indices by name. Other names are fine too, if the arguments
leave only one way to match them.

```tensy
affine(x[i ...], w[i o], b[o]) = x *i w + b

two(x[n a], w1[a h], b1[h], w2[h c], b2[c])
    y = tanh(affine(x, w1, b1))
    affine(y, w2, b2)
```

In the first call `b[o]` gets `b1[h]`, so `o` is `h`. Then `w[i o]` gets
`w1[a h]`, so `i` is `a`. The compiler uses only names for this, never lengths.
An editor shows the result, `affine{a h}`, when you hover over the call.

If some names differ and several ways would work, the call is an error, even if one
way keeps more names than another. Choose by listing the indices, in the order in
which the function's parameters first mention them.

```tensy
scores(x[b k]) = softmax{k}(x)
```

Here `softmax(x)` could also mean `softmax{b}(x)`. You can always write the
list. It helps when it tells the reader which axis a function works on.

[Tags](#what-an-index-means) rule out matches that make no sense. If a function
tags its index, only an index with the same tag matches it, or one without a tag that
has the same letter.

```tensy
attend(x[b p c]) = attn(x, x{p → p'}, x{p → p'})
```

The standard library declares `attn(q[d ...], k[(s) d ...], v[(s) e ...])` and
tags `d` and `e` as `Channel` and `s` as `Position`. So `d` and `e` are `c`, and
`s` is `p'`. Without tags, `d` could also be `b`. Tags catch mistakes too:
`conv(x, w)` is an error if `x` has only a `Batch` and a `Channel`, since `conv`
needs a `Position`. A list can match any index.

| In a signature | Meaning |
| --- | --- |
| `x[i]` | has index `i` and no other |
| `x[i ...]` | may have more. They pass through to the result |
| `x[(i)]` | `i` may also stand for several indices, as in `softmax{(h w)}(x)`. If the function joins them, their order matters and the call has to list them |
| `x[i]int` | an element type: `float`, `int`, `bool`, `&j` or a record. Without one, any type goes. `x : [i]int` means the same, and `tensy fmt` writes the short form |
| `n : int` | an element type without indices, after a colon |
| `lr` | any value. Its indices pass through, as with `...` |

The names after `→` in a call rename the result. They follow the order in which
the declared result lists them, or all of them if there are several.

```tensy
half(x[p ...]) → [q ...] = for q < x.p // 2: x[p=2 * q]

quarter(x[h w]) = half{w → w'}(half{h → h'}(x))
```

Extra indices follow the same rule as operators, so one argument must have
all of them. To pair the rest, put `for` around the call.

A function body is one expression after `=`, or indented lines of which the
last is the result. `a, b` returns two values, and `x, y = f(z)` unpacks them.
A name gets a value only once in a function. A loop variable may reuse a name
from outside the loop, as in `fold i with w = w`.
Functions cannot call themselves. When you compile a function, its untyped
parameters are `float` inputs.

Names and helpers are for the reader. A step with a name of its own, a helper, another
order of lines or other letters in a file give the same program, with the same gradient
and the same fast operations. Equal expressions run once, also if they are loops, so
`loss(w, x), grad{w}(loss)(w, x)` needs one forward pass. Two things do depend on names:
[random numbers](#random-numbers) and what a [plan](plan.md) says about a path.

### Saying what lengths have to be

`assert` checks a fact about lengths when compiling, and rejects a condition
that depends on data. `out` is the result, unless something else in the function has that
name.

```tensy
enlarge(x[p c], skip[p c], w[r c c']) → [p c]
    assert skip.p == x.p * w.r and out.p == skip.p
    skip + upconv(x, w){c' → c}
```

The first condition checks the resolution of the skip connection before
the addition. The second checks the length of the result after the
compiler has determined its shape. Both checks happen during compilation.
Writing them in one assertion with `and` has the same effect as writing
them separately.

Assertions are optional. Use them to state a requirement at a function
boundary or to restrict the inputs further. See [checking](#checking)
for the constraints the compiler can infer.

## Loops

`for i:` treats every position on its own. A loop goes through them in order and
carries values from one step to the next. `fold i with` returns the last value, and
`scan i with` returns the value after every step, along `i`.

```tensy
newton(a[...]) = fold s < 6 with x = 1: (x + a / x) / 2

balance(gain[t], start) = scan t with total = start: total + gain

fibonacci(n : int)
    a, b = fold s < n with a = 0, b = 1:
        next = a + b
        b, next
    a
```

After the colon comes one expression, or indented lines like those of a function. On
the same line, put several values in parentheses, as in `(b, a + b)`.

Inside `for` or a loop, a tensor with index `t` reads its entry for this step.
Write `gain[t=t - 1]` to read another one.

## Records

A record groups tensors. A type says which indices each field has, and gives a length
only where it is always the same, as in `k : [r<2 c]float`. The indices of the fields stay
out of sight until you read one, so records with different sizes combine freely.

```tensy
type Layer
    k : [i o]float
    b : [o]float

dense(x[i ...], w : Layer) = x *i w.k + w.b

average(ws[m]Layer) = mean{m} ws

blend(a, p : Layer, q : Layer) = Layer(k=a * p.k + (1 - a) * q.k, b=a * p.b + (1 - a) * q.b)
```

An array of records is a record of arrays. Arithmetic, reductions, selections
and `for` act on every field, and reading a field gives the same answer before
or after.

## Naming indices across resolutions

Use index names for the roles of dimensions, and variable names for the stages of a
model. In [UNETR](../examples/unetr.tensy), the transformer uses `tok` for tokens
and `dim` for their features. Every decoder stage uses `p` for places and `c` for
channels, at every resolution.

```tensy
type UpW
    wt : [r<2 c c']float
    k  : [u c c']float

up(x[p c], skip[p c], w : UpW) → [p c]
    assert skip.p == 2 * x.p
    fine = upconv(x, w.wt)
    relu(conv([c: fine{c' → c}, skip], w.k)){c' → c}
```

In the call `y3 = up(y4, skip3, w.u4)`, `y4` can have 32 places while `skip3` has 64. `up`
doubles those of `x`, so `fine` and `skip` have the same number where they meet. No function
mentions a batch, since the network treats each example on its own. The loss runs it
with `for b: unetr(x, w)`.

## Gradients

`grad{w}(f)(args)` is the gradient of `f` for its parameter `w`, with the
structure of `w`. `f` must return a single number. `value_and_grad` returns
the pair of value and gradient.

```tensy
loss(w[i], x[i], y) = (x *i w - y)^2

step(w[i], x[b i], y[b])
    g = for b: grad{w}(loss)(w, x, y)
    w - 0.1 * mean{b} g
```

`for b:` gives a gradient per example. `stopgrad(x)` is `x` with a
gradient of zero.

A function that draws random numbers draws new ones for each `b`, and its gradient belongs
to the same numbers as its value: `for b: value_and_grad{x}(noisy)(x)`.

A value that the result does not use has a gradient of zero, even where its
derivative is infinite. So `sum{i} (sqrt(x) if x > 0 else 0)` has a gradient of 0
at `x = 0`, where PyTorch and JAX return NaN.

## Numbers

- `+ - * / // % ^` read a condition as 0 or 1, so `sum{i} (x > 0)` counts.
  `and`, `or`, `not`, `any`, `all` and the test of `a if c else b` accept only
  conditions.
- `/` gives a float. `//` rounds down and `%` takes the sign of the divisor,
  as in Python. Dividing a whole number by a 0 that is known when compiling is an
  error, also in `randint(0)`, unless it happens in a branch of an `if`. A 0 in the data gives
  a meaningless number, and the plan line `check` stops there.
- `a < b < c` means `a < b and b < c`.
- An `int` can be passed or returned where a `float` is declared.
- The `max` of nothing is `-inf` and the `min` is `inf`, or the smallest and
  largest integer. Tied entries share the gradient, not always equally.
- Elementwise functions are `abs ceil cos erf exp floor log round sign sin
  sqrt stopgrad tan tanh`. `floor`, `ceil` and `round` give an `int`, which can
  be a position. Constants are `inf`, `pi`, `true` and `false`.

Files say `float` and leave the format to the compiler or a
[plan](plan.md#choosing-formats).

## Random numbers

- `rand()` is a number from 0 up to 1, all equally likely.
- `randint(n)` is an integer from 0 to `n - 1`, all equally likely.
- `normal()` has mean 0 and variance 1.

Each call draws a new number for every index of a `for` around it, every step of a
loop, and every index that a function is repeated over.

```tensy
noisy(x[...]) = x + normal()

walk(x[b d]) → [b d]
    fold step < 10 with x = x: noisy(x)
```

Here every entry of `x` moves on its own in every step. `noisy(x)` gives exactly the same
numbers as `for b, d: noisy(x)`.

To use one number in several places, draw it outside and give it a name.

```tensy
cones(size : int) → [h k]
    radius = for k < 16: 6 + 4 * rand()
    for h < size, k: h / radius
```

Every cone `k` has one radius. With `6 + 4 * rand()` inside the last line, it would have
another one in each row `h`. Hover over `rand` in the editor to see which indices have
numbers of their own. `x * rand()` is an error if `x` has an index such as `b`, since one
number for all of `b` could be a mistake.

### The seed of a program

A function that draws numbers has one more input, `seed`, which can be any integer.

```sh
tensy run examples/flow.tensy seed=0
```

From Python it is the last argument, as in `model.loss(w, x, step)`. Pass another one in
each step of a training loop, or every step sees the same numbers.

A number depends only on this seed, on the indices and steps around the call, and on its
[path](#paths), such as `main/nets/start/wx/rand`. The order of evaluation, the
number of devices and other calls do not matter. A new name for a variable or function
on the path does give new numbers. Two calls with the same path are an error, as in
`rand() + rand()`. Give each a name.

### Choosing seeds yourself

`rand(seed)`, `randint(seed, n)` and `normal(seed)` always give the same number for the same
seed, wherever they are. `hash(seed, i, j)` makes a new seed from a seed and any number of
integers. Use them to repeat numbers on purpose, for example to compare learning
rates on the same noise:

```tensy
descend(rate : float, seed : int)
    fold step < 100 with w = 1.0: w - rate * (w + normal(hash(seed, step)))

compare() = for r < 3: descend(0.1 * (r + 1), 7)
```

`hash(seed, i, j)` is the same as `hash(hash(seed, i), j)`, so a function can make more seeds
from the one it gets. Do not add to a seed or multiply it: `rand(2 * seed)` and
`rand(seed + 1)` are the same number when `seed` is 1.

Use `randint(n)` and not `floor(n * rand())`. In 16 bits, a number just below 1 becomes 1,
and then `floor` gives `n`.

These functions are in the [standard library](../examples/stdlib.tensy). Only `hash`, which
takes any number of arguments, and the three calls without a seed are special.

## Checking

`tensy check` evaluates functions with several sets of sample lengths.
It can diagnose a missing axis, for example, without any input data.
As it evaluates a function, the compiler tracks how lengths arise from
the inputs and which operations require them to agree.

`tensy shapes` prints the resulting signatures. The editor shows the
same information on hover and in optional inlay hints. The following
examples include a pooling operation, a loss, a reshape and a square
matrix requirement.

```text
maxpool(x[p ...]) → [p ...]float where out.p = x.p // 2
pooled(guess[b p], y[b p]) → float where y.p = guess.p // 2
patchify(x[p c ...], w[r c m]) → [p m ...]float where x.p = out.p * w.r
cholesky(m[i j ...]) → [i j ...]float where m.i = m.j
```

In the first line, `out.p` describes the result. In the second,
`y.p` describes a requirement on an input. Both follow from pooling.
A signature can also include explicit assertions and constraints
inherited from calls. After three conditions the display counts the rest.

The inferred summary can omit requirements. Compilation checks the
actual lengths for each call, including any explicit assertions. For
example, a selection `x[i=5]` fails to compile when `x.i` is 3. Positions
computed from tensor data follow the [selection rules](#selecting-and-rearranging).

## Paths

The path of a value lists the functions and variables that lead to it, starting
with the function you compile.

```tensy
scaled(x[i])
    top = max{i} abs(x)
    x / top

similar(x[i], y[i])
    a = scaled(x)
    b = scaled(y)
    sum{i} a * b
```

`similar/a/scaled/top` and `similar/b/scaled/top` are the two maxima, and
`similar/a/scaled` is what the first call returns. The fields of a record that
you build count as variables, and a line that assigns several names goes by the
first. The last line of a function adds no variable to the path. Functions of other
files go without their file, so `adam` stands for `muon.adam`.

`--probe` also returns the values at some paths. The end of a path is enough,
`*` stands for one name and `**` for any number. Values inside a loop over `t`
have the index `t`, with one entry per step. `[t=-1]` picks the last one, and
slices work as in Python, so `[t=::10]` keeps every tenth step and `[t=-100:]`
the last hundred. Steps that you leave out take no memory.

```sh
tensy run --probe 'g/loss[step=::10]' examples/spiral.tensy
tensy run --probe 'trained/g[step=-1],map/net' -o log.npz examples/spiral.tensy
```

With `sum{i} scaled(x) * scaled(y)`, both maxima would be `similar/scaled/top`.
Asking for that path is an error that shows which call needs a name.

[Plans](plan.md) use the same paths to log values in every run, to choose formats
and to recompute loops in the backward pass.

## Running

`tensy run` calls `main` with inputs from the command line and prints the
result. It reads the files that yours uses, so `tensy run examples/sweep.tensy` finds
`spiral.Net` in `spiral.tensy`. `main` always comes from a file that you name.

```tensy
main(x[i d])
    y = x{i → j}
    sqrt(for i j: sum{d} (x - y)^2)
```

```sh
tensy run distances.tensy x=points.csv
tensy run distances.tensy x='[[0, 0], [3, 0], [0, 4]]'
```

An input is a number, a nested list, or a `.csv`, `.npy` or `.npz` file. Its
shape sets the lengths of its indices. A parameter `n : int` can set others,
as in `for k < n:`. `w=weights.npz` fills the fields of a record `w`, and an
`.npz` file without a name holds several inputs. `-o out.npz` before the files
saves every result under its name, for NumPy or for the next run.

A terminal shows a result as a picture if each of its last two indices has 16
positions or more. The colors run from dark blue for the smallest number to
yellow for the largest, and infinite numbers stay empty. If an index
called `rgb` of length 3 follows, it is red, green and blue, from 0 to 1. Conditions become dots.
More than ten pictures play as a film of five seconds, along the indices before
the picture, and shrink to fit the screen. Ctrl-C jumps to the last one, which stays.
A list of more than ten numbers gets a curve, with a logarithmic scale if they are
positive and more than a factor of 1000 apart.
In a file or a pipe, numbers stay numbers unless you set `CLICOLOR_FORCE=1`, and
nothing moves.

## Calling Tensy from JAX

[`python/tensy.py`](../python/tensy.py) makes the functions of a file work inside
`jax.jit` and `jax.grad`. Install it with `pip install './python[jax]'`. It needs the
`tensy` command.

```python
unet = tensy.load("examples/unet.tensy")
loss, grads = jax.jit(jax.value_and_grad(unet.loss))(params, x, y)
```

A record is a dict with one entry per field, and several results are a tuple.
A Python integer passed for an `int` can set lengths. Tensy compiles the
function again for new shapes, and writes its gradient. Instead of `jax.vmap`,
put `for b:` in the program.

### What Python knows about a function

`inputs` and `results` say by path which indices each array has, in order, with their
tags and comments from the `index` block:

```python
gpt2 = tensy.load("examples/gpt2.tensy")
gpt2.loss.inputs["tk"]                       # [b pos]&vo
gpt2.loss.inputs["tk"].indices[0].meaning    # 'text in the batch'
gpt2.loss.inputs["p.bl.at.w"]                # [l j<3 dim h c]float
```

A type gives the shapes of all its fields, so you don't have to write them again to make
the first weights. Say how long each index is:

```python
shapes = gpt2.Weights.shapes(vo=50257, pos=1024, dim=768, h=12, c=64, f=3072, l=12)
weights = jax.tree.map(lambda x: 0.02 * rng.normal(size=x.shape), shapes)
```

If a letter has several lengths, put a path in front, as in
`shapes(l=12, **{"decoder.blocks.l": 4})`. That one holds for the fields below
`decoder.blocks`.

### What a call checks

- A result with two or more indices needs an order in the signature, such as `→ [b pos]`.
- Every argument has the type of its parameter. Whole numbers also work as `float`, so
  images can stay in 8 bits until they reach the GPU. Nothing else is converted.
- Positions such as `tk[b pos]&vo` lie inside their index. That needs their values, so it
  works for NumPy arrays that you pass outside `jax.jit`. Elsewhere, a plan with
  [`check`](plan.md#finding-nan-and-overflow) looks at them, and without it they read the
  nearest entry.

### Plans

`tensy.load(file, "fast.plan")` applies one or more [plans](plan.md) to the functions
that you call. If a plan has `log` lines, `tensy.load(file, "fast.plan", log=...)` needs
a function or a `.jsonl` path that [gets the values](plan.md#logging). This works inside
`jax.jit`, `jax.grad` and `jax.lax.scan`, and on several devices. To get the values
back as `(result, logged)` instead, call `fn.probe("f/h", "g/loss[step=::10]")`, also
with `jax.value_and_grad(..., has_aux=True)`. Logged values are for looking only: a loss
computed from them has a gradient of zero. Every line of a plan has to fit the function
that you call, so load the file again without the plan for the others. On a GPU, Tensy's
products use all bits of `f32`. Those of JAX only do if `jax_default_matmul_precision` is
`"highest"`.

## Calling Tensy from PyTorch

[`python/tensy_torch.py`](../python/tensy_torch.py) compiles and runs Tensy
programs inside the Python process, with OpenXLA and without JAX. `just install-lib`
builds the library that it needs, and `pip install -e './python[torch]'` installs it.

```python
import torch, tensy_torch as tensy

unet = tensy.load("examples/unet.tensy")
loss = unet.loss(params, x, y)
loss.backward()
```

Functions and types describe themselves and check their arguments as in JAX. Here
`shapes` gives tensors on the `meta` device, and every call looks at the positions.

Records are nested dicts of `torch.Tensor` or `nn.Parameter`. A function can be a
whole loss or one layer of an `nn.Module`: the forward pass saves what the backward
pass needs, as in PyTorch. Plans, `log=...` and `fn.probe(...)` work the same way as in
the JAX bridge.

Programs run on the CPU, and tensors on a GPU are copied there and back. A gradient
of a gradient, such as a gradient penalty, raises an error.

## Syntax

```ebnf
file      = (record | indices | function | constant)*
record    = "type" NAME NEWLINE INDENT (NAME+ ":" type NEWLINE)+ DEDENT
indices   = "index" NEWLINE INDENT (NAME+ [":" NAME] NEWLINE)+ DEDENT
function  = NAME "(" [param ("," param)*] ")" ["→" type ("," type)*] ("=" values NEWLINE | body)
constant  = assign
param     = NAME [shape [elem] | ":" type]     # y[i j]int, or y : [i j]int
type      = shape [elem] | elem
shape     = "[" (NAME ["<" size] | "(" NAME ")" | "...")* "]"
size      = NUMBER | NAME ("." NAME)*          # 3, n or w.k.r
elem      = "float" | "int" | "bool" | "&" [NAME "."] NAME | path
path      = [NAME "."] NAME                    # muon.adam is the adam of another file

body      = NEWLINE INDENT statement* values NEWLINE DEDENT
statement = "assert" expr NEWLINE | assign
assign    = (NAME ("," NAME)* | "[" NAME+ ":" parts "]") "=" values NEWLINE
parts     = part ("," part)* [","]
part      = NAME | "[" parts "]"               # as many levels of brackets as in an array
values    = expr ("," expr)*

expr      = or ["if" or "else" expr]
or, and, not, compare, sum, product            # as in Python, loosest first
product   = unary (("*" | "/" | "//" | "%" | contract) unary)*
contract  = "*" NAME | "*{" NAME+ "}"          # a space before, none after the star
unary     = "-" unary | REDUCTION "{" NAME+ "}" product | postfix ["^" unary]
postfix   = primary ("." NAME | "[" (NAME "=" expr)+ "]" | "{" (names | slice)+ "→" names+ "}" | "{" slice+ "}")*
slice     = NAME "[" [expr] ":" [expr] "]"
primary   = NUMBER | NAME | "(" values ")" | array | call | loop
array     = "[" NAME+ ":" items "]"
items     = item ("," item)* [","]
item      = expr | "[" items "]"               # as many levels of brackets as there are names
call      = path ["{" names* ["→" names*] "}"] "(" [arg ("," arg)*] ")"
          | ("grad" | "value_and_grad") "{" NAME "}" "(" path ")" "(" [arg ("," arg)*] ")"
arg       = [NAME "="] expr                    # names are for the fields of a record
names     = NAME | "(" (NAME ["<" size])+ ")"
loop      = "for" bound ("," bound)* ":" (expr | body)
          | ("fold" | "scan") NAME ["<" sum] "with" NAME "=" expr ("," NAME "=" expr)* ":" (expr | body)
bound     = NAME+ | NAME "<" sum
```

A name starts with a letter and can end in primes, as in `p'`. Comments start
with `#`. Line breaks inside brackets don't matter. `->`, `<=`, `>=` and `!=`
are the same as `→`, `≤`, `≥` and `≠`, and `tensy fmt` writes the latter.
