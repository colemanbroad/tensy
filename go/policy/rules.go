// Package policy provides source path matching for external compiler controls.
package policy

import (
	"fmt"
	"strings"
)

// Directive is one policy option such as `recompute`, `compute f64`, or `layout z y x`.
type Directive struct {
	Key  string
	Args []string
}

func (d Directive) String() string {
	if len(d.Args) == 0 {
		return d.Key
	}
	return d.Key + " " + strings.Join(d.Args, " ")
}

// Rule targets a scope path pattern, output name, domain, or `*` (global).
type Rule struct {
	Target     string
	Directives []Directive
	Line       int
}

// Parse reads target: directive arguments lines shared by schedules and precision policies.
func Parse(src, kind string, knownDirectives map[string]bool) ([]Rule, error) {
	var rules []Rule
	lines := strings.Split(strings.ReplaceAll(src, "\r\n", "\n"), "\n")
	for idx, raw := range lines {
		lineNo := idx + 1
		if ci := strings.IndexByte(raw, '#'); ci >= 0 {
			raw = raw[:ci]
		}
		line := strings.TrimSpace(raw)
		if line == "" {
			continue
		}
		colon := strings.IndexByte(line, ':')
		if colon <= 0 {
			return nil, fmt.Errorf("%s line %d: expected 'target: directives'", kind, lineNo)
		}
		target := strings.TrimSpace(line[:colon])
		rhs := strings.TrimSpace(line[colon+1:])
		if target == "" || rhs == "" {
			return nil, fmt.Errorf("%s line %d: empty target or directives", kind, lineNo)
		}
		var dirs []Directive
		for _, seg := range strings.Split(rhs, ";") {
			seg = strings.TrimSpace(seg)
			if seg == "" {
				continue
			}
			toks := strings.Fields(seg)
			key := strings.ToLower(toks[0])
			if !knownDirectives[key] {
				return nil, fmt.Errorf("%s line %d: unknown directive %q", kind, lineNo, toks[0])
			}
			dirs = append(dirs, Directive{Key: key, Args: toks[1:]})
		}
		if len(dirs) == 0 {
			return nil, fmt.Errorf("%s line %d: no directives", kind, lineNo)
		}
		rules = append(rules, Rule{Target: target, Directives: dirs, Line: lineNo})
	}
	return rules, nil
}

func matchSeg(pat, actual string) bool {
	if pat == "*" {
		return true
	}
	if strings.HasPrefix(pat, "(") && strings.HasSuffix(pat, ")") {
		for _, alt := range strings.Split(pat[1:len(pat)-1], "|") {
			if strings.TrimSpace(alt) == actual {
				return true
			}
		}
		return false
	}
	return pat == actual
}

// MatchSegments matches a segment pattern (supporting `*`, `**`, `(a|b)`) against a scope path.
// If pattern has no `**` and starts at any top-level function (suffix match), it matches
// any call stack whose suffix equals pattern (per host-interface.md).
func MatchSegments(pat, actual []string) bool {
	var rec func(pi, ai int) bool
	rec = func(pi, ai int) bool {
		if pi == len(pat) {
			return ai == len(actual)
		}
		if pat[pi] == "**" {
			if rec(pi+1, ai) {
				return true
			}
			if ai < len(actual) {
				return rec(pi, ai+1)
			}
			return false
		}
		if ai >= len(actual) {
			return false
		}
		if matchSeg(pat[pi], actual[ai]) {
			return rec(pi+1, ai+1)
		}
		return false
	}
	if rec(0, 0) {
		return true
	}
	// Allow anchoring at any intermediate function in the call stack (e.g. `softmax/ex` matches `main/softmax/ex`).
	for start := 1; start < len(actual); start++ {
		if rec(0, start) {
			return true
		}
	}
	return false
}

// Applies matches a rule's target with the path of a scope. A standalone * sets
// what the compiled function starts with.
func Applies(target, path []string) bool {
	if len(target) == 1 && target[0] == "*" {
		return len(path) == 1
	}
	return MatchSegments(target, path)
}

func Match(pattern, path string) bool {
	return MatchSegments(strings.Split(pattern, "/"), strings.Split(path, "/"))
}
