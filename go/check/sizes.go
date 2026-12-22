package check

// Symbolic sizes: exact rational polynomials in base domain sizes.
// Adapted from tensy-go/go/check/sizes.go.

import (
	"math/big"
	"sort"
	"strconv"
	"strings"

	"tensy/syntax"
)

type symPow struct {
	sym string
	pow int
}

type mono []symPow

func (m mono) key() string {
	parts := make([]string, len(m))
	for i, f := range m {
		parts[i] = f.sym + "\x00" + strconv.Itoa(f.pow)
	}
	return strings.Join(parts, "\x01")
}

func monoOf(key string) mono {
	if key == "" {
		return nil
	}
	var m mono
	for _, part := range strings.Split(key, "\x01") {
		f := strings.SplitN(part, "\x00", 2)
		k, _ := strconv.Atoi(f[1])
		m = append(m, symPow{f[0], k})
	}
	return m
}

// Poly is a multivariate polynomial with rational coefficients; nil means unknown.
type Poly struct {
	terms map[string]*big.Rat
}

func newPoly(t map[string]*big.Rat) *Poly {
	p := &Poly{terms: map[string]*big.Rat{}}
	for k, c := range t {
		if c.Sign() != 0 {
			p.terms[k] = new(big.Rat).Set(c)
		}
	}
	return p
}

func ConstRat(c *big.Rat) *Poly { return newPoly(map[string]*big.Rat{"": c}) }
func ConstInt(n int64) *Poly    { return ConstRat(big.NewRat(n, 1)) }
func Sym(s string) *Poly        { return newPoly(map[string]*big.Rat{mono{{s, 1}}.key(): big.NewRat(1, 1)}) }

func (p *Poly) Add(o *Poly) *Poly {
	if p == nil || o == nil {
		return nil
	}
	t := map[string]*big.Rat{}
	for k, c := range p.terms {
		t[k] = new(big.Rat).Set(c)
	}
	for k, c := range o.terms {
		if x, ok := t[k]; ok {
			t[k] = new(big.Rat).Add(x, c)
		} else {
			t[k] = new(big.Rat).Set(c)
		}
	}
	return newPoly(t)
}

func (p *Poly) Neg() *Poly {
	if p == nil {
		return nil
	}
	t := map[string]*big.Rat{}
	for k, c := range p.terms {
		t[k] = new(big.Rat).Neg(c)
	}
	return newPoly(t)
}

func (p *Poly) Sub(o *Poly) *Poly { return p.Add(o.Neg()) }

func (p *Poly) Mul(o *Poly) *Poly {
	if p == nil || o == nil {
		return nil
	}
	t := map[string]*big.Rat{}
	for k1, c1 := range p.terms {
		for k2, c2 := range o.terms {
			pows := map[string]int{}
			for _, f := range monoOf(k1) {
				pows[f.sym] += f.pow
			}
			for _, f := range monoOf(k2) {
				pows[f.sym] += f.pow
			}
			var m mono
			for s, k := range pows {
				m = append(m, symPow{s, k})
			}
			sort.Slice(m, func(i, j int) bool { return m[i].sym < m[j].sym })
			key := m.key()
			c := new(big.Rat).Mul(c1, c2)
			if x, ok := t[key]; ok {
				t[key] = new(big.Rat).Add(x, c)
			} else {
				t[key] = c
			}
		}
	}
	return newPoly(t)
}

func (p *Poly) Constant() *big.Rat {
	if p == nil {
		return nil
	}
	if len(p.terms) == 0 {
		return new(big.Rat)
	}
	if c, ok := p.terms[""]; ok && len(p.terms) == 1 {
		return c
	}
	return nil
}

func (p *Poly) Equal(o *Poly) bool {
	if p == nil || o == nil {
		return p == o
	}
	if len(p.terms) != len(o.terms) {
		return false
	}
	for k, c := range p.terms {
		d, ok := o.terms[k]
		if !ok || c.Cmp(d) != 0 {
			return false
		}
	}
	return true
}

// EvalSize evaluates a Tensy size expression into a symbolic polynomial.
func EvalSize(e syntax.Expr, lookup func(string) *Poly) *Poly {
	switch v := e.(type) {
	case *syntax.Num:
		if n, err := strconv.ParseInt(v.Text, 10, 64); err == nil {
			return ConstInt(n)
		}
		return nil
	case *syntax.SizeExpr:
		if nm, ok := v.Expr.(*syntax.Name); ok {
			if lookup != nil {
				if p := lookup(nm.ID); p != nil {
					return p
				}
			}
			return Sym(nm.ID)
		}
		return nil
	case *syntax.Unary:
		if v.Op == "-" {
			return EvalSize(v.Operand, lookup).Neg()
		}
		if v.Op == "+" {
			return EvalSize(v.Operand, lookup)
		}
		return nil
	case *syntax.Binary:
		l, r := EvalSize(v.Left, lookup), EvalSize(v.Right, lookup)
		if l == nil || r == nil {
			return nil
		}
		switch v.Op {
		case "+":
			return l.Add(r)
		case "-":
			return l.Sub(r)
		case "*":
			return l.Mul(r)
		case "/", "//":
			if rc := r.Constant(); rc != nil && rc.Sign() != 0 {
				return l.Mul(ConstRat(new(big.Rat).Inv(rc)))
			}
			return nil
		}
	}
	return nil
}

// ShowPoly formats a polynomial for diagnostics.
func ShowPoly(p *Poly) string {
	if p == nil {
		return "?"
	}
	if len(p.terms) == 0 {
		return "0"
	}
	keys := make([]string, 0, len(p.terms))
	for k := range p.terms {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var parts []string
	for _, k := range keys {
		c := p.terms[k]
		m := monoOf(k)
		var factors []string
		for _, f := range m {
			if f.pow == 1 {
				factors = append(factors, "|"+f.sym+"|")
			} else {
				factors = append(factors, "|"+f.sym+"|^"+strconv.Itoa(f.pow))
			}
		}
		if len(factors) == 0 {
			parts = append(parts, c.RatString())
		} else if c.Cmp(big.NewRat(1, 1)) == 0 {
			parts = append(parts, strings.Join(factors, " * "))
		} else {
			parts = append(parts, c.RatString()+" * "+strings.Join(factors, " * "))
		}
	}
	return strings.Join(parts, " + ")
}
