// Package precision resolves the numerical choices in a .prec file.
package precision

import (
	"fmt"
	"slices"
	"strings"

	"tensy/policy"
)

// Lines identify the winning directive for each setting. Zero means the host default.
type Lines struct{ Storage, Compute, Accumulate int }

type Mode struct {
	Storage, Compute, Accumulate string
	Coarse                       string `json:",omitempty"` // "tf32" if a GPU may round the f32 operands of products and convolutions
	Lines                        Lines
}

func Uniform(dtype string) Mode { return Mode{Storage: dtype, Compute: dtype, Accumulate: dtype} }

var formats = map[string]bool{"bf16": true, "f32": true, "f64": true}

type rule struct {
	target []string
	line   int
	mode   Mode
}

type Policy struct{ rules []rule }

func Parse(src string) (*Policy, error) {
	rules, err := policy.Parse(src, "precision", map[string]bool{"bf16": true, "f32": true, "f64": true, "storage": true, "compute": true, "accumulate": true})
	if err != nil {
		return nil, err
	}
	p := &Policy{}
	for _, r := range rules {
		var m Mode
		for _, d := range r.Directives {
			if formats[d.Key] && len(d.Args) == 0 {
				m = Uniform(d.Key)
				continue
			}
			if d.Key == "compute" && slices.Equal(d.Args, []string{"tf32"}) {
				m.Compute, m.Coarse = "f32", "tf32"
				continue
			}
			if formats[d.Key] || len(d.Args) != 1 || !formats[d.Args[0]] {
				return nil, fmt.Errorf("precision line %d: invalid directive %q (formats: bf16, f32, f64, and tf32 for compute)", r.Line, d.String())
			}
			switch d.Key {
			case "storage":
				m.Storage = d.Args[0]
			case "compute":
				m.Compute, m.Coarse = d.Args[0], ""
			case "accumulate":
				m.Accumulate = d.Args[0]
			}
		}
		p.rules = append(p.rules, rule{strings.Split(r.Target, "/"), r.Line, m})
	}
	return p, nil
}

// A resolver keeps match diagnostics local to one compilation.
type Resolver struct {
	rules []rule
	used  []bool
}

func (p *Policy) Resolver() *Resolver {
	if p == nil {
		return nil
	}
	return &Resolver{p.rules, make([]bool, len(p.rules))}
}

// At inherits the enclosing scope. The global * sets defaults only once.
// More local matches override individual choices in file order.
func (r *Resolver) At(path []string, m Mode) Mode {
	if r == nil {
		return m
	}
	for i, rule := range r.rules {
		if !policy.Applies(rule.target, path) {
			continue
		}
		r.used[i] = true
		if rule.mode.Storage != "" {
			m.Storage = rule.mode.Storage
			m.Lines.Storage = rule.line
		}
		if rule.mode.Compute != "" {
			m.Compute, m.Coarse = rule.mode.Compute, rule.mode.Coarse
			m.Lines.Compute = rule.line
		}
		if rule.mode.Accumulate != "" {
			m.Accumulate = rule.mode.Accumulate
			m.Lines.Accumulate = rule.line
		}
	}
	return m
}

// Check reports a rule that nothing used. hint explains a path that matches nothing.
func (r *Resolver) Check(hint func(path string) string) error {
	if r != nil {
		for i, ok := range r.used {
			if !ok {
				target := strings.Join(r.rules[i].target, "/")
				return fmt.Errorf("precision line %d: %q matched no scope or binding%s", r.rules[i].line, target, hint(target))
			}
		}
	}
	return nil
}
