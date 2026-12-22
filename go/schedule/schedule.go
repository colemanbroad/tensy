// Package schedule parses, validates, and dumps plain-data external schedule
// files (design/scheduling.md).
//
// Format:
//
//	# target: directive; directive
//	*:             separable auto
//	gpttrain:      recompute
//	out:           layout z h w
//	Batch:         shard gpu
//
// Rule: a schedule may control how code runs (layout, checkpointing,
// separable rewrites, bounds checking, tiling/sharding hints), never the
// mathematical values defined by the Tensy source.
package schedule

import (
	"strings"
	"tensy/policy"
)

type Directive = policy.Directive
type Rule = policy.Rule

// Schedule is a collection of path- or domain-addressed scheduling rules.
type Schedule struct {
	Rules []Rule
}

var knownDirectives = map[string]bool{
	"recompute":    true,
	"save":         true,
	"layout":       true,
	"trust_bounds": true,
	"check_bounds": true,
	"separable":    true,
	"tile":         true,
	"shard":        true,
	"block":        true,
	"prefetch":     true,
	"store":        true,
	"stream":       true,
}

func Parse(src string) (*Schedule, error) {
	rules, err := policy.Parse(src, "schedule", knownDirectives)
	if err != nil {
		return nil, err
	}
	return &Schedule{Rules: rules}, nil
}

// Format prints the schedule in aligned canonical form (editable lockfile format).
func (s *Schedule) Format() string {
	if s == nil || len(s.Rules) == 0 {
		return ""
	}
	maxT := 0
	for _, r := range s.Rules {
		if len(r.Target) > maxT {
			maxT = len(r.Target)
		}
	}
	var b strings.Builder
	for _, r := range s.Rules {
		parts := make([]string, len(r.Directives))
		for i, d := range r.Directives {
			parts[i] = d.String()
		}
		pad := strings.Repeat(" ", maxT-len(r.Target)+1)
		b.WriteString(r.Target)
		b.WriteByte(':')
		b.WriteString(pad)
		b.WriteString(strings.Join(parts, "; "))
		b.WriteByte('\n')
	}
	return b.String()
}

// Decision retains the line of the winning directive. Zero indicates a default.
type Decision struct {
	Value string
	Line  int
}

// Resolve uses the same precedence for lowering and inspection. Bounds and
// separable are global settings. Layout and checkpointing are path-specific.
func (s *Schedule) Resolve(target, setting string) Decision {
	var result Decision
	if s == nil {
		return result
	}
	for _, r := range s.Rules {
		if target != "" && !policy.Match(r.Target, target) {
			continue
		}
		for _, d := range r.Directives {
			switch setting {
			case "checkpoint":
				if d.Key == "recompute" || d.Key == "save" {
					result = Decision{d.Key, r.Line}
				}
			case "layout":
				if d.Key == "layout" && len(d.Args) > 0 {
					result = Decision{strings.Join(d.Args, " "), r.Line}
				}
			case "separable":
				if d.Key == "separable" && len(d.Args) > 0 {
					mode := "auto"
					if strings.EqualFold(d.Args[0], "off") || strings.EqualFold(d.Args[0], "false") {
						mode = "off"
					}
					result = Decision{mode, r.Line}
				}
			case "bounds":
				if d.Key == "trust_bounds" || d.Key == "check_bounds" {
					result = Decision{d.Key, r.Line}
				}
			}
		}
	}
	return result
}

func (s *Schedule) RematFor(target string) (bool, bool) {
	d := s.Resolve(target, "checkpoint")
	return d.Value == "recompute", d.Line != 0
}

func (s *Schedule) OutputLayout(path string) []string {
	return strings.Fields(s.Resolve(path, "layout").Value)
}

func (s *Schedule) SeparableEnabled() bool { return s.Resolve("", "separable").Value != "off" }
func (s *Schedule) TrustBounds() bool      { return s.Resolve("", "bounds").Value == "trust_bounds" }
