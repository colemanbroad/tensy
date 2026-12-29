# The Tensy language

Tensy describes computations on tensors whose dimensions have names. The names
decide what lines up with what. `tensy check` runs every program below, so
this page can't drift from the compiler.

```tensy
# Average the values y, giving more weight to points x close to each query.
smooth(x[n d], y[n], at[m d], width) → [m]
    dist = for m n: sum{d} (at - x)^2
    w    = softmax{n}(-dist / width)
    w *n y
```

`x[n d]` has a length for `n` and one for `d`. The result has one number per
`m`. Nothing here says which dimension comes first in memory, because no rule
of the language depends on it.

## Indices

An index is a name with one length. Within a function a name always means the
same index, and a tensor uses each of its indices once.

| Write | Meaning |
| --- | --- |
| `\|i\|` | the length of `i` |
| `i` | the position along `i`, inside `for i:` or a loop over `i` |
| `for i < 3:` | a new index of length 3 |
| `\|i\| = 3` | the same, on a line of its own |

Parameters bring their indices with them. Any other index needs a length
before you use it. The length must be an integer known when compiling, such as
`|p| // 2` or an `int` parameter passed with `--static`.

```tensy
ramp(n : int) = for i < n: i / |i|

halve(x[p]) = mean{r} for q < |p| // 2, r < 2: x[p=2 * q + r]
```

The `<` belongs to the name in front of it, and a comma ends the length. So
`for i j < 3:` gives a length only to `j`. The index keeps its length for the rest of
the function. Write `|i| = n` on its own line if several loops use the index, or
if its length is needed before the first one.

A line such as `|j| = 3` or `eps = 1e-5` at the top of a file holds for that
file.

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
as `→ [m]` must list exactly those, and sets their order for the caller.
Without one, they follow the order in which the function first names them,
leaving out lengths such as `|i|`.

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

The number of items sets the length. So `quarter_turn` accepts only a `v` with
`|d| = 2`, and calling it with vectors in space is an error.

An item can be any expression, including a tensor or a record. Items combine like
the operands of `+`, so one of them must have every index of the others:
`[i: -x, 0, x]` has the indices of `x` and a new one, `i`. None may have `i`
already.

A list always adds an index, so `[i: x, y]` stacks `x` and `y`. To put them end to end
along their index `p` instead, flatten the two, as in `[i: x, y]{(i p) → q}`. If their
lengths differ, give each its own index name and use `concat(x, y)` from the standard
library.

To take a tensor apart, select its entries, as in `x, y = p[d=0], p[d=1]`.

## Selecting and rearranging

| Write | Result |
| --- | --- |
| `x[i=0]` | one entry along `i`, so `i` is gone |
| `x[i=pick]` | an entry for each value of `pick`, with the indices of `pick` |
| `x[h=row w=col]` | both at once, one entry per pair of positions |
| `x{i → j}` | the same tensor with `i` called `j` |
| `x{(h w) → e}` | `h` and `w` joined into one index, with `w` moving fastest |
| `x{e → (h w)}` | the reverse. All but one of the lengths must be known |
| `x{i j → j i}` | several renames at once, paired by their order. This one swaps two names |
| `x{t[5:10] → s}` | the entries 5 to 9 along `t`, along a new index `s` |

Positions outside the range read the nearest entry. Mask them if you want
another value there. It is an error if all the positions are known to be
outside, or if the index is empty.

A slice has fewer entries than `t`, so it needs a new name. Leave out an end to start
at the first entry or stop after the last one, and count from the back with `|t|`:

```tensy
next_token(z[t word], text : [t]&word) = xent(z{t[:|t| - 1] → s}, text{t[1:] → s})
```

Both slices have `|t| - 1` entries, which the compiler checks. The ends are
integers known when compiling, from 0 to `|t|`. A start that depends on data works
with a selection such as `for s < 3: x[t=start + s]`. A step does too, as in
`for s < |t| // 2: x[t=2 * s]`.

```tensy
diagonal(m[i j]) = for i: m[j=i]

blur(x[p], k[u])
    r   = |u| // 2
    win = for p u: x[p=p + u - r] if 0 ≤ p + u - r < |p| else 0
    win *u k
```

`&i` is the type of a position along `i`. Results of `argmax{i}` and
`argsort{i}` have it, and so do parameters such as token numbers. It can only
select along `i`. A coordinate, as in `m[j=i]` above, is a plain integer and can
select along any index. So is the result of arithmetic on a position, but
`if` and `max` of positions still give a position.

```tensy
lookup(table[word dim], text : [t]&word) = table[word=text]
```

An index can also occur only as `&i`. Then it is the one that the caller's positions
belong to, with its name and length. Below, `votes(labels)` has the index `class`.

```tensy
count(x : [n]&i) → [i] = for i: sum{n} (x == i)

votes(label : [n]&class) → [class] = count(label) / |n|
```

Plain integers belong to no index. So if you pass those, `count` gets the length of
`i` from the caller only if that has an `i` of its own.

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

If several ways would work, a name that can stay matched does. If that leaves
more than one, the call is an error. Choose by listing the indices, in the order
in which the function's parameters first mention them.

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
| `x : [i]int` | an element type: `float`, `int`, `bool`, `&j` or a record. Without one, any type goes |
| `lr` | any value. Its indices pass through, as with `...` |

The names after `→` in a call rename the result. They follow the order of the
declared result.

```tensy
half(x[p ...]) → [q ...] = for q < |p| // 2: x[p=2 * q]

quarter(x[h w]) = half{w → w'}(half{h → h'}(x))
```

Extra indices follow the same rule as operators, so one argument must have
all of them. To pair the rest, put `for` around the call.

A function body is one expression after `=`, or indented lines of which the
last is the result. `a, b` returns two values, and `x, y = f(z)` unpacks them.
A name gets a value only once in a function. A loop variable may reuse a name
from outside the loop, as in `fold i with w = w`.
`assert` checks a fact about lengths when compiling, and rejects a condition
that depends on data. Functions cannot call themselves. When you compile a
function, its untyped parameters are `float` inputs.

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

A record groups tensors. Its fields' indices stay out of sight until you read
the field, so records with different internal sizes combine freely.

```tensy
type Layer
    k : [i o]float
    b : [o]float

dense(x[i ...], w : Layer) = x *i w.k + w.b

average(ws : [m]Layer) = mean{m} ws

blend(a, p : Layer, q : Layer) = Layer(k=a * p.k + (1 - a) * q.k, b=a * p.b + (1 - a) * q.b)
```

An array of records is a record of arrays. Arithmetic, reductions, selections
and `for` act on every field, and reading a field gives the same answer before
or after. Each record that a function makes has its own lengths.

### Naming indices across resolutions

Use index names for the roles of axes and variable names for the stages of a
model. In [UNETR](../examples/unetr.tensy), the transformer uses `tok` for tokens
and `dim` for embedding features. Every decoder stage uses `p` for spatial
positions and `c` for channels.

```tensy
type FeatureMap
    data : [p c]float

type UpW
    wt : [r c c']float
    k  : [u c c']float

up(x : FeatureMap, skip : FeatureMap, w : UpW) → FeatureMap
    fine = upconv(x.data, w.wt)
    both = concat{→ join}(fine, skip.data{p c → p' c"})
    next = conv{p' join u c'}(both, w.k{c → join})
    FeatureMap(data=relu(next){p' c' → p c})
```

The call `y3 = up(y4, skip3, w.u4)` tells you which skip the decoder
uses. Each map has its own `p` and `c`, so `y4` can have 32 positions while
`skip3` has 64. No function mentions a batch, since the network treats each
example on its own. The loss runs it with `for b: unetr(x, w)`.

Keep the renames where the tensors meet. Here `upconv` doubles the resolution,
giving `fine` the indices `[p' c']`. Naming the skip's positions `p'` requires
the two maps to have the same number of positions. Naming its channels `c"`
keeps them separate from `c'` until `concat` joins them. The next stage gets
a fresh map with the familiar names `p` and `c`.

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

A value that the result does not use has a gradient of zero, even where its
derivative is infinite. So `sum{i} (sqrt(x) if x > 0 else 0)` has a gradient of 0
at `x = 0`, where PyTorch and JAX return NaN.

## Numbers

- `+ - * / // % ^` read a condition as 0 or 1, so `sum{i} (x > 0)` counts.
  `and`, `or`, `not`, `any`, `all` and the test of `a if c else b` accept only
  conditions.
- `/` gives a float. `//` rounds down and `%` takes the sign of the divisor,
  as in Python.
- `a < b < c` means `a < b and b < c`.
- An `int` can be passed or returned where a `float` is declared.
- The `max` of nothing is `-inf` and the `min` is `inf`, or the smallest and
  largest integer. Tied entries share the gradient, not always equally.
- Elementwise functions are `abs ceil cos erf exp floor log round sign sin
  sqrt stopgrad tan tanh`. `floor`, `ceil` and `round` give an `int`, which can
  be a position. Constants are `inf`, `pi`, `true` and `false`.

Files say `float` and leave the format to the compiler. See
[floating-point precision](precision.md).

## Checking

`tensy check` evaluates every function with several sets of made-up lengths. It
finds mistakes in names, types and indices, and assertions, lengths and
positions that are wrong whatever the input. A mistake that depends on real
lengths, such as `x[i=5]` when `i` has 3 entries, is reported when you compile.

`tensy shapes` prints what every function returns. After `where`, it says what
callers cannot see from the indices.

```text
maxpool(x[p ...]) → [p' ...]float where |p'| = |p| // 2
patchify(x[p c ...], w[r c m]) → [p' m ...]float where |p| = |p'| * |r|
cholesky(m[i j ...]) → [i j ...]float where |i| = |j|
up(x : [b]Level, skip : [b]Level, k : UpW) → [b]Level where |skip.p| = 2 * |x.p| and |k.k.c| = |skip.c| + |k.c'|
```

These are the lengths of indices that only the result has, lengths that have to
match although their names differ, and what the assertions say. They include what
the functions inside need. After three requirements, it only counts the rest.
Positions that could fall outside an index are not mentioned.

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

[Precision rules](precision.md#scopes) use the same paths, and so do schedules,
which change how a program runs but not what it computes.

```text
loss:    recompute
gpt2/x:  save
out.wp:  layout dim pos
```

`recompute` repeats the steps of a loop in the backward pass instead of storing
their values. It covers every loop at or below its path, and the innermost rule
wins. For the GPT-2 example with 8 layers, `gpt2/x: recompute` lowers the
workspace from 102 to 22 MiB and takes 28% longer. `layout` orders the indices of
an output in memory. Pass the file with `--schedule`, which `tensy run` takes too.
`tensy hlo --dump-schedule` prints the choices for a program, and
`tensy hlo --summary` prints how many operations of each kind it has, how much each
loop saves for the gradient, and the largest values.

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
as in `|k| = n`. `w=weights.npz` fills the fields of a record `w`, and an
`.npz` file without a name holds several inputs. `-o out.npz` before the files
saves every result under its name, for NumPy or for the next run.

A terminal shows a result as a picture if each of its last two indices has 16
positions or more. The colors run from dark blue for the smallest number to
yellow for the largest, and infinite numbers stay empty. If a third index of
length 3 follows, it is red, green and blue, from 0 to 1. Conditions become dots.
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

`tensy.load(file, precision="fast.prec", schedule="mem.sched")` sets
[formats](precision.md) and [schedules](#paths) inside the functions. Call
`fn.probe("f/h", "g/loss[step=::10]")` to get `(result, logged)` with the
probed inner values in a dict; it works inside `jax.jit` and with
`jax.value_and_grad(..., has_aux=True)`. The logged values are for looking only: a
loss computed from them has a gradient of zero. On a GPU, Tensy's products use all
bits of `f32`. Those of JAX only do if `jax_default_matmul_precision` is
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

Records are nested dicts of `torch.Tensor` or `nn.Parameter`. A function can be a
whole loss or one layer of an `nn.Module`: the forward pass saves what the backward
pass needs, as in PyTorch. `tensy.load(file, precision=..., schedule=...)` and
`fn.probe(...)` work the same way as in the JAX bridge.

Programs run on the CPU, and tensors on a GPU are copied there and back. A gradient
of a gradient, such as a gradient penalty, raises an error.

## Syntax

```ebnf
file      = (record | indices | function | constant)*
record    = "type" NAME NEWLINE INDENT (NAME+ ":" type NEWLINE)+ DEDENT
indices   = "index" NEWLINE INDENT (NAME+ [":" NAME] NEWLINE)+ DEDENT
function  = NAME "(" [param ("," param)*] ")" ["→" type] ("=" values NEWLINE | body)
constant  = length | assign
param     = NAME [shape | ":" type]
type      = shape [elem] | elem
shape     = "[" (NAME | "(" NAME ")" | "...")* "]"
elem      = "float" | "int" | "bool" | "&" NAME | path
path      = [NAME "."] NAME                    # muon.adam is the adam of another file

body      = NEWLINE INDENT statement* values NEWLINE DEDENT
statement = "assert" expr NEWLINE | length | assign
length    = "|" NAME "|" "=" expr NEWLINE
assign    = NAME ("," NAME)* "=" values NEWLINE
values    = expr ("," expr)*

expr      = or ["if" or "else" expr]
or, and, not, compare, sum, product            # as in Python, loosest first
product   = unary (("*" | "/" | "//" | "%" | contract) unary)*
contract  = "*" NAME | "*{" NAME+ "}"          # a space before, none after the star
unary     = "-" unary | REDUCTION "{" NAME+ "}" product | postfix ["^" unary]
postfix   = primary ("." NAME | "[" (NAME "=" expr)+ "]" | "{" (names | slice)+ "→" names+ "}")*
slice     = NAME "[" [expr] ":" [expr] "]"
primary   = NUMBER | NAME | "|" NAME "|" | "(" values ")" | array | call | loop
array     = "[" NAME+ ":" items "]"
items     = item ("," item)* [","]
item      = expr | "[" items "]"               # as many levels of brackets as there are names
call      = path ["{" names* ["→" names*] "}"] "(" [arg ("," arg)*] ")"
          | ("grad" | "value_and_grad") "{" NAME "}" "(" path ")" "(" [arg ("," arg)*] ")"
arg       = [NAME "="] expr                    # names are for the fields of a record
names     = NAME | "(" NAME+ ")"
loop      = "for" bounds ":" (expr | body)
          | ("fold" | "scan") NAME ["<" sum] "with" NAME "=" expr ("," NAME "=" expr)* ":" (expr | body)
bounds    = NAME+ ["<" sum ["," bounds]]       # the length belongs to the name in front
```

A name starts with a letter and can end in primes, as in `p'`. Comments start
with `#`. Line breaks inside brackets don't matter. `->`, `<=`, `>=` and `!=`
are the same as `→`, `≤`, `≥` and `≠`, and `tensy fmt` writes the latter.
