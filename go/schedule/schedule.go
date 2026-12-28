// Package schedule reads files that say how a program runs without changing its results:
//
//	train:       recompute     # repeat loop steps in the backward pass, here and in everything it calls
//	gpt2/x:      save          # store their values instead, for the loop assigned to x
//	out:         layout z h w  # order of an output's indices in memory
package schedule

import (
	"fmt"
	"slices"
	"strings"

	"tensy/policy"
)

type Schedule struct{ Rules []policy.Rule }

func Parse(src string) (*Schedule, error) {
	rules, err := policy.Parse(src, "schedule", map[string]bool{"recompute": true, "save": true, "layout": true})
	return &Schedule{rules}, err
}

// Add appends one rule.
func (s *Schedule) Add(target, key string, args ...string) {
	s.Rules = append(s.Rules, policy.Rule{Target: target, Directives: []policy.Directive{{Key: key, Args: args}}})
}

// Format writes the rules with aligned directives.
func (s *Schedule) Format() string {
	width, out := 0, ""
	for _, r := range s.Rules {
		width = max(width, len(r.Target)+1)
	}
	for _, r := range s.Rules {
		var parts []string
		for _, d := range r.Directives {
			parts = append(parts, d.String())
		}
		out += fmt.Sprintf("%-*s %s\n", width, r.Target+":", strings.Join(parts, "; "))
	}
	return out
}

// Decision is a setting and the line that chose it. Line zero is the default.
type Decision struct {
	Value string
	Line  int
}

// Resolver answers for one compilation and remembers which rules it used.
type Resolver struct {
	rules []policy.Rule
	used  map[int]bool
}

func (s *Schedule) Resolver() *Resolver {
	if s == nil {
		s = &Schedule{}
	}
	return &Resolver{s.Rules, map[int]bool{}}
}

// Layout is the order asked for the indices of an output. The last rule that lists all of them wins.
func (r *Resolver) Layout(output string, indices []string) (out Decision) {
	for _, rule := range r.rules {
		for _, d := range rule.Directives {
			if d.Key == "layout" && slices.Equal(slices.Sorted(slices.Values(d.Args)), slices.Sorted(slices.Values(indices))) && policy.Match(rule.Target, output) {
				out, r.used[rule.Line] = Decision{strings.Join(d.Args, " "), rule.Line}, true
			}
		}
	}
	return out
}

// Backward tells whether the backward pass of a loop should save or recompute its steps.
// A loop follows the innermost scope around it that has a rule.
func (r *Resolver) Backward(path []string) (out Decision) {
	for i := range path {
		for _, rule := range r.rules {
			for _, d := range rule.Directives {
				if d.Key != "layout" && policy.Applies(strings.Split(rule.Target, "/"), path[:i+1]) {
					out, r.used[rule.Line] = Decision{d.Key, rule.Line}, true
				}
			}
		}
	}
	return out
}

// Check reports a rule that nothing used. hint explains a path that matches nothing.
func (r *Resolver) Check(hint func(path string) string) error {
	for _, rule := range r.rules {
		if !r.used[rule.Line] {
			return fmt.Errorf("schedule line %d: %q matched no loop, or no output with these indices%s", rule.Line, rule.Target, hint(rule.Target))
		}
	}
	return nil
}
