// Package schedule reads files that say how a program runs without changing its results:
//
//	gpttrain: recompute      # or save, for loop steps in the backward pass
//	out:      layout z h w   # order of an output's indices in memory
package schedule

import (
	"fmt"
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

// Layout is the order of indices asked for an output. The last matching rule wins.
func (s *Schedule) Layout(output string) Decision {
	return s.find(output, func(d policy.Directive) (string, bool) { return strings.Join(d.Args, " "), d.Key == "layout" })
}

// Recompute says whether a function's backward pass repeats loop steps instead of saving them.
func (s *Schedule) Recompute(fn string) bool {
	return s.find(fn, func(d policy.Directive) (string, bool) { return d.Key, d.Key != "layout" }).Value == "recompute"
}

func (s *Schedule) find(target string, pick func(policy.Directive) (string, bool)) (out Decision) {
	if s == nil {
		return out
	}
	for _, r := range s.Rules {
		for _, d := range r.Directives {
			if v, ok := pick(d); ok && policy.Match(r.Target, target) {
				out = Decision{v, r.Line}
			}
		}
	}
	return out
}
