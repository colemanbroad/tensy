// Package plan reads .plan files. Each line leads to a value of a program by its path and says how to
// round it, how to run it or whether to log it, so that the program itself holds only the math:
//
//	*:                 compute bf16; accumulate f32  # formats of floating-point numbers
//	gpt2/x:            recompute                     # repeat the steps of this loop in the backward pass
//	attn:              fused                         # fail if this attention cannot run as one call on a GPU
//	gpt2:              check                         # stop at the first NaN and name its path
//	out.wp:            layout dim pos                # order of a result's indices in memory
//	g/loss[step=::10]: log                           # also return this value
//	train/g:           log rms                       # or what a function makes of it
package plan

import (
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"tensy/syntax"
)

// Rule is one setting for the values that a path leads to.
type Rule struct {
	At   syntax.Pos // of the path. One from a flag has no line
	Path []string
	Pick map[string]Pick // entries of indices, for log or plot
	Key  string
	Args []string
	View map[string]string // visual role -> an index, or a value with coordinates along one, for plot
	mode Mode              // for formats
}

// Plan holds the rules of one or more files. Later rules win.
type Plan []Rule

// Setting explains a word that can follow a path, for the editor.
type Setting struct{ Key, Args, Text string }

var PlotRoles = []string{"x", "y", "xy", "point", "rgb", "hue", "band", "row", "col", "frame"}

// Places are the roles that show where an entry lies. They also take a value, as in x=lr.
var Places = []string{"x", "y", "hue", "row", "col", "frame"}

var Settings = []Setting{
	{"log", "[FUNCTION]", "Also return this value, or what a function of one argument makes of it. It does not change the results."},
	{"plot", "ROLES", "Draw a result or logged value by mapping visual roles (`x`, `y`, `xy`, `point`, `rgb`, `hue`, `band`, `row`, `col`, `frame`) to indices, as in `plot x=step hue=c`. `x=lr` can also be a value with one of the indices, and shows its numbers instead of positions. Does not imply log."},
	{"recompute", "", "Repeat the steps of the loops at or below this path in the backward pass, instead of storing their values. It does not change the results."},
	{"save", "", "Store what the backward pass needs from the loops at or below this path, which is the default. It does not change the results."},
	{"fused", "", "Every attention at or below this path has to run as one call of NVIDIA's cuDNN on a GPU. If one cannot, compiling fails and says why. It does not change the results."},
	{"check", "", "Stop at the first value at or below this path that becomes NaN or infinite, or whose integers need more than 64 bits, and name its path and step. It does not change the results."},
	{"layout", "INDICES", "Order of the indices of a result in memory, such as `out: layout b i`. It does not change the results."},
	{"storage", "FORMAT", "Round values to `bf16`, `f32` or `f64` where they get a name, enter a function or leave it. It can change the results."},
	{"compute", "FORMAT", "Compute in `bf16`, `f32` or `f64`. With `tf32`, a GPU may round the operands of products. It can change the results."},
	{"accumulate", "FORMAT", "Add up sums, means and products in `bf16`, `f32` or `f64`. It can change the results."},
	{"bf16", "", "Store, compute and add up in 16 bits. It can change the results."},
	{"f32", "", "Store, compute and add up in 32 bits. It can change the results."},
	{"f64", "", "Store, compute and add up in 64 bits. It can change the results."},
}

var Formats = []string{"bf16", "f32", "f64"}

// Mode is the format of each step of a computation.
type Mode struct {
	Storage, Compute, Accumulate string
	Coarse                       string `json:",omitempty"` // "tf32" if a GPU may round the f32 operands of products and convolutions
}

func Uniform(format string) Mode { return Mode{Storage: format, Compute: format, Accumulate: format} }

// ---- reading ----

// Load reads files in order and stops at the first error.
func Load(paths []string) (p Plan, err error) {
	for _, path := range paths {
		src, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		rules, errs := Parse(path, string(src))
		if len(errs) > 0 {
			return nil, errs[0]
		}
		p = append(p, rules...)
	}
	return p, nil
}

func Parse(file, src string) (p Plan, errs []*syntax.Error) {
	for n, line := range strings.Split(src, "\n") {
		line, _, _ = strings.Cut(line, "#")
		// part is a piece of the line without the spaces around it.
		part := func(from, to int) (string, syntax.Pos) {
			text := strings.TrimSpace(line[from:to])
			col := utf8.RuneCountInString(line[:from+strings.Index(line[from:to], text)])
			return text, syntax.Pos{File: file, Line: n + 1, Col: col, End: col + utf8.RuneCountInString(text)}
		}
		all, at := part(0, len(line))
		if all == "" {
			continue
		}
		colon := Colon(line)
		if colon < 0 {
			errs = append(errs, &syntax.Error{Pos: at, Msg: "a line needs a path and a setting, as in g/loss: log"})
			continue
		}
		text, at := part(0, colon)
		rule, err := target(text, at)
		if err != nil {
			errs = append(errs, err)
			continue
		}
		before := len(p) + len(errs)
		for from := colon + 1; from <= len(line); {
			to := len(line)
			if i := strings.IndexByte(line[from:], ';'); i >= 0 {
				to = from + i
			}
			text, at := part(from, to)
			if from = to + 1; text == "" {
				continue
			}
			words := strings.Fields(text)
			rule.Key, rule.Args = words[0], words[1:]
			if msg := rule.wrong(); msg != "" {
				errs = append(errs, &syntax.Error{Pos: at, Msg: msg})
				continue
			}
			p = append(p, rule)
		}
		if len(p)+len(errs) == before {
			errs = append(errs, &syntax.Error{Pos: at, Msg: fmt.Sprintf("'%s' has no setting, such as log", text)})
		}
	}
	return p, errs
}

// Colon finds the one between path and settings, since slices such as [step=::10] have others.
func Colon(line string) int {
	inside := false
	return strings.IndexFunc(line, func(c rune) bool {
		inside = c == '[' || inside && c != ']'
		return c == ':' && !inside
	})
}

// Log is a rule for a path that a flag or program gives.
func Log(path string) (Rule, error) {
	r, err := target(strings.TrimSpace(path), syntax.Pos{File: "probe " + path})
	if err != nil {
		return r, err
	}
	r.Key = "log"
	return r, nil
}

func target(text string, at syntax.Pos) (Rule, *syntax.Error) {
	r := Rule{At: at, Pick: map[string]Pick{}}
	path, picks, sliced := strings.Cut(text, "[")
	if sliced {
		picks, ok := strings.CutSuffix(picks, "]")
		if !ok {
			return r, r.Fail("a closing ] is missing")
		}
		for _, part := range strings.FieldsFunc(picks, func(c rune) bool { return c == ',' || c == ' ' }) {
			name, entries, _ := strings.Cut(part, "=")
			x, ok := ParsePick(entries, 1)
			if !ok {
				return r, r.Fail("write a position as i=0 or a slice as i=::10, not %q", part)
			}
			r.Pick[name] = x
		}
	}
	r.Path = strings.Split(path, "/")
	if slices.Contains(r.Path, "") || strings.ContainsAny(path, " \t") {
		return r, r.Fail("'%s' is not a path such as f/x", path)
	}
	return r, nil
}

// IsResult tells whether a rule targets a function result such as out, out_0 or out.w.
func (r Rule) IsResult() bool {
	if len(r.Path) != 1 {
		return false
	}
	p := r.Path[0]
	return p == "out" || strings.HasPrefix(p, "out_") || strings.HasPrefix(p, "out.")
}

// wrong says what is wrong with a setting, and works out its format.
func (r *Rule) wrong() string {
	formats := Formats
	one := func() string {
		if len(r.Args) != 1 || !slices.Contains(formats, r.Args[0]) {
			return fmt.Sprintf("%s needs one of %s", r.Key, strings.Join(formats, ", "))
		}
		return ""
	}
	if r.mode, r.View = (Mode{}), nil; len(r.Pick) > 0 && r.Key != "log" && r.Key != "plot" {
		return fmt.Sprintf("only log and plot can pick entries of an index, not %s", r.Key)
	}
	if r.Key == "plot" && len(r.Pick) > 0 && r.IsResult() {
		return "the plot of a result shows all of it. To pick entries, log a value inside the program"
	}
	switch r.Key {
	case "bf16", "f32", "f64", "recompute", "save", "fused", "check":
		if len(r.Args) > 0 {
			return fmt.Sprintf("%s stands alone. Put ; before the next setting", r.Key)
		}
		if slices.Contains(Formats, r.Key) {
			r.mode = Uniform(r.Key)
		}
	case "storage":
		if msg := one(); msg != "" {
			return msg
		}
		r.mode.Storage = r.Args[0]
	case "compute":
		formats = append(slices.Clone(Formats), "tf32")
		if msg := one(); msg != "" {
			return msg
		}
		if r.mode.Compute = r.Args[0]; r.Args[0] == "tf32" {
			r.mode.Compute, r.mode.Coarse = "f32", "tf32"
		}
	case "accumulate":
		if msg := one(); msg != "" {
			return msg
		}
		r.mode.Accumulate = r.Args[0]
	case "layout":
		if len(r.Args) == 0 {
			return "layout needs the indices in order, as in out: layout b i"
		}
	case "log":
		if len(r.Args) > 1 {
			return "log takes at most one function, as in log rms"
		}
	case "plot":
		if len(r.Args) == 0 {
			return "plot needs role=index pairs, as in plot x=step hue=lr"
		}
		view, seenAxes := map[string]string{}, map[string]string{}
		for _, arg := range r.Args {
			role, axis, ok := strings.Cut(arg, "=")
			if !ok || role == "" || axis == "" {
				return fmt.Sprintf("write plot roles as role=index (such as x=step), not %q", arg)
			}
			if !slices.Contains(PlotRoles, role) {
				return fmt.Sprintf("unknown plot role '%s'. Use one of %s", role, strings.Join(PlotRoles, ", "))
			}
			if _, dup := view[role]; dup {
				return fmt.Sprintf("plot role '%s' is given twice", role)
			}
			if prev, dup := seenAxes[axis]; dup {
				return fmt.Sprintf("index '%s' cannot be both '%s' and '%s'", axis, prev, role)
			}
			view[role], seenAxes[axis] = axis, role
		}
		_, hasX := view["x"]
		_, hasY := view["y"]
		_, hasXY := view["xy"]
		_, hasRGB := view["rgb"]
		_, hasBand := view["band"]
		_, hasHue := view["hue"]
		_, hasPoint := view["point"]
		switch {
		case !hasX && !hasXY:
			return "plot needs either x=... or xy=..."
		case hasXY && (hasX || hasY):
			return "plot cannot combine xy with x or y"
		case hasY && !hasX:
			return "plot with y also needs x"
		case hasRGB && (!hasX || !hasY):
			return "plot role 'rgb' needs both x and y"
		case hasBand && (!hasX || hasY):
			return "plot role 'band' is for 1D curves (x without y)"
		case hasHue && hasY:
			return "plot role 'hue' is for curves and points, not for images. Use row, col or frame"
		case hasPoint && !hasXY:
			return "plot role 'point' needs xy. Use hue for several curves"
		}
		r.View = view
	default:
		var known []string
		for _, s := range Settings {
			known = append(known, s.Key)
		}
		return fmt.Sprintf("there is no setting '%s'. Use one of %s", r.Key, strings.Join(known, ", "))
	}
	return ""
}

func (r Rule) Fail(format string, args ...any) *syntax.Error {
	return &syntax.Error{Pos: r.At, Msg: fmt.Sprintf(format, args...)}
}

// Pick selects entries of an index, either one as in i=-1 or a slice as in i=::10.
// They are From, From+By, and so on.
type Pick struct {
	Text            string // after i=
	One             bool
	From, By, Count int64
}

// ParsePick reads a position or a slice as Python does, for an index of this length.
// Negative numbers count from the end.
func ParsePick(text string, size int64) (p Pick, ok bool) {
	parts := strings.Split(text, ":")
	at := []int64{0, size, 1}
	for i, part := range parts {
		if part == "" && len(parts) > 1 {
			continue
		}
		n, err := strconv.ParseInt(part, 10, 64)
		if err != nil || i > 2 || i == 2 && n < 1 {
			return p, false
		}
		if n < 0 {
			n += size
		}
		at[i] = n
	}
	if len(parts) == 1 {
		return Pick{text, true, at[0], 1, 1}, true
	}
	from, to := max(at[0], 0), min(at[1], size)
	return Pick{text, false, from, at[2], max(0, (to-from+at[2]-1)/at[2])}, true
}

// String writes the rules with aligned settings.
func (p Plan) String() string {
	width, out := 0, ""
	for _, r := range p {
		width = max(width, utf8.RuneCountInString(strings.Join(r.Path, "/"))+1)
	}
	for _, r := range p {
		out += fmt.Sprintf("%-*s %s\n", width, strings.Join(r.Path, "/")+":", strings.Join(append([]string{r.Key}, r.Args...), " "))
	}
	return out
}

// ---- matching ----

// Match tells whether a path ends as a pattern says. * stands for one name, ** for any number and (a|b) for either.
func Match(pattern, path []string) bool {
	for from := range path {
		if fits(pattern, path[from:]) {
			return true
		}
	}
	return false
}

func fits(pattern, path []string) bool {
	switch {
	case len(pattern) == 0:
		return len(path) == 0
	case pattern[0] == "**":
		return fits(pattern[1:], path) || len(path) > 0 && fits(pattern, path[1:])
	case len(path) == 0:
		return false
	}
	step, either := strings.CutPrefix(pattern[0], "(")
	names := []string{step}
	if either {
		names = strings.Split(strings.TrimSuffix(step, ")"), "|")
	}
	return (step == "*" || slices.Contains(names, path[0])) && fits(pattern[1:], path[1:])
}

// covers is Match for settings that everything below a path inherits. There, * alone sets what the compiled function starts with.
func (r Rule) covers(path []string) bool {
	if len(r.Path) == 1 && r.Path[0] == "*" {
		return len(path) == 1
	}
	return Match(r.Path, path)
}

// Resolver answers for one compilation and remembers which rules it used.
type Resolver struct {
	rules  Plan
	used   []bool
	Rounds bool // whether any rule sets a format
	Checks bool // whether any rule looks for NaN
}

func (p Plan) Resolver() *Resolver {
	return &Resolver{p, make([]bool, len(p)), slices.ContainsFunc(p, func(r Rule) bool { return r.mode != Mode{} }), slices.ContainsFunc(p, func(r Rule) bool { return r.Key == "check" })}
}

// Mode changes the formats of the scope around a path as its rules say.
func (r *Resolver) Mode(path []string, m Mode) Mode {
	if r.Checks {
		r.Check(path)
	}
	if !r.Rounds {
		return m
	}
	for i, rule := range r.rules {
		x := rule.mode
		if x == (Mode{}) || !rule.covers(path) {
			continue
		}
		r.used[i] = true
		if x.Storage != "" {
			m.Storage = x.Storage
		}
		if x.Compute != "" {
			m.Compute, m.Coarse = x.Compute, x.Coarse
		}
		if x.Accumulate != "" {
			m.Accumulate = x.Accumulate
		}
	}
	return m
}

// Loop is "recompute", "save" or "" for the backward pass of a loop. The innermost scope around it that has a rule decides.
func (r *Resolver) Loop(path []string) (choice string) {
	for i := range path {
		for j, rule := range r.rules {
			if (rule.Key == "recompute" || rule.Key == "save") && rule.covers(path[:i+1]) {
				choice, r.used[j] = rule.Key, true
			}
		}
	}
	return choice
}

// Fused returns the rule that wants an attention at this path to run as one call, if there is one.
func (r *Resolver) Fused(path []string) (rule Rule, ok bool) {
	for i := range path {
		for j, x := range r.rules {
			if x.Key == "fused" && x.covers(path[:i+1]) {
				rule, ok, r.used[j] = x, true, true
			}
		}
	}
	return rule, ok
}

// Check tells whether to look for NaN and overflow at a path.
func (r *Resolver) Check(path []string) (ok bool) {
	for i := range path {
		for j, x := range r.rules {
			if x.Key == "check" && x.covers(path[:i+1]) {
				ok, r.used[j] = true, true
			}
		}
	}
	return ok
}

// Layout is the order asked for the indices of a result, or nil. The rule has to list all of them.
func (r *Resolver) Layout(result string, indices []string) (order []string) {
	for i, rule := range r.rules {
		b1 := rule.Key == "layout" && Match(rule.Path, []string{result})
		if b1 && slices.Equal(slices.Sorted(slices.Values(rule.Args)), slices.Sorted(slices.Values(indices))) {
			order, r.used[i] = rule.Args, true
		}
	}
	return order
}

// Logs lists the rules that log the value at a path, by their place in the plan.
func (r *Resolver) Logs(path []string) (found []int) {
	for i, rule := range r.rules {
		if rule.Key == "log" && Match(rule.Path, path) {
			found, r.used[i] = append(found, i), true
		}
	}
	return found
}

// Plots lists the inner plot rules whose path matches path, without marking them used yet.
func (r *Resolver) Plots(path []string) (found []int) {
	for i, rule := range r.rules {
		if rule.Key == "plot" && !rule.IsResult() && Match(rule.Path, path) {
			found = append(found, i)
		}
	}
	return found
}

// Use marks rule i as used and returns it.
func (r *Resolver) Use(i int) Rule {
	r.used[i] = true
	return r.rules[i]
}

// Used reports whether rule i has already matched.
func (r *Resolver) Used(i int) bool {
	return r.used[i]
}

// Plot returns the last matching plot rule for a result such as out or out_0.
func (r *Resolver) Plot(result string) (rule Rule, ok bool) {
	for i, x := range r.rules {
		if x.Key == "plot" && x.IsResult() && Match(x.Path, []string{result}) {
			rule, ok, r.used[i] = x, true, true
		}
	}
	return rule, ok
}

// Reads tells whether a plot may take the value at a path as coordinates.
func (r *Resolver) Reads(path []string) bool {
	for _, rule := range r.rules {
		for role, name := range rule.View {
			if slices.Contains(Places, role) && Match(strings.Split(name, "/"), path) {
				return true
			}
		}
	}
	return false
}

// Unused reports the rules that fit nothing, so that a new name in the program cannot silently switch one off.
// hint explains a path that matches nothing.
func (r *Resolver) Unused(hint func(path string) string) (errs []*syntax.Error) {
	for i, rule := range r.rules {
		if r.used[i] {
			continue
		}
		what := "no function or variable"
		switch rule.Key {
		case "recompute", "save":
			what = "no loop"
		case "fused":
			what = "no attention"
		case "layout":
			what = "no result with the indices " + strings.Join(rule.Args, " ")
		case "log":
			what = "nothing to log"
		case "plot":
			if rule.IsResult() {
				what = "no result"
			} else {
				what = "nothing to plot (add log for an inner value)"
			}
		}
		path := strings.Join(rule.Path, "/")
		errs = append(errs, rule.Fail("'%s' matches %s%s", path, what, hint(path)))
	}
	return errs
}
