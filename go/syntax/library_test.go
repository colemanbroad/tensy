package syntax

import (
	"errors"
	"strings"
	"testing"
)

// A command names functions as a program does: files that it was not given need their name in front.
func TestFind(t *testing.T) {
	sources := map[string]string{
		"d/a.tensy": "f(x) = b.f(x)\ng(x) = x\nrelu(x) = x\n",
		"d/b.tensy": "f(x) = c.h(x)\n",
		"d/c.tensy": "h(x) = x\ng(x) = 2 * x\n",
		"e/a.tensy": "f(x) = 3 * x\n",
	}
	for _, c := range []struct{ given, name, want string }{
		{"d/a.tensy", "f", "d/a.tensy:1:1"},
		{"d/a.tensy", "a.f", "d/a.tensy:1:1"},
		{"d/a.tensy", "b.f", "d/b.tensy:1:1"},
		{"d/a.tensy", "g", "d/a.tensy:2:1"},
		{"d/a.tensy", "h", "there is no function 'h'. Did you mean c.h?"},
		{"d/a.tensy", "b.h", "there is no function 'b.h'. Did you mean c.h?"},
		{"d/a.tensy", "k", "there is no function 'k'"},
		{"d/a.tensy", "relu", "d/a.tensy:3:1"},
		{"d/b.tensy", "relu", "stdlib.tensy:"},
		{"d/a.tensy", "stdlib.relu", "stdlib.tensy:"},
		{"d/a.tensy d/c.tensy", "h", "d/c.tensy:1:1"},
		{"d/a.tensy d/b.tensy", "f", "'f' could be a.f at d/a.tensy:1:1 or b.f at d/b.tensy:1:1"},
		{"d/a.tensy e/a.tensy", "a.f", "'a.f' could be a.f at d/a.tensy:1:1 or a.f at e/a.tensy:1:1"},
	} {
		var files []*File
		for _, path := range strings.Fields(c.given) {
			files = append(files, Parse(path, sources[path]))
		}
		files = Complete(files, func(path string) ([]byte, error) {
			if src, ok := sources[path]; ok {
				return []byte(src), nil
			}
			return nil, errors.New("no such file")
		})
		fn, err := Find(files, c.name)
		got := ""
		if err != nil {
			got = err.Error()
		} else {
			got = fn.Pos.String()
		}
		if got != c.want && !(strings.HasSuffix(c.want, ":") && strings.HasPrefix(got, c.want)) {
			t.Errorf("%s in %s gives %s, not %s", c.name, c.given, got, c.want)
		}
	}
}
