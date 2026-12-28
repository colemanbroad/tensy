package syntax

import (
	"fmt"
	"path/filepath"
	"slices"
	"strings"

	"tensy/examples"
)

// Library is the path of the standard library inside the command.
const Library = "stdlib.tensy"

// IsLibrary tells whether a file is the standard library, inside the command or in a folder.
func IsLibrary(path string) bool { return Module(path) == Module(Library) }

// Module is what other files call a file, as in muon.adam for a function of muon.tensy.
func Module(path string) string { return strings.TrimSuffix(filepath.Base(path), ".tensy") }

// Complete adds the standard library and the files that others name, such as muon.tensy for muon.adam.
// It looks for them next to the file that names them, and leaves out those that read cannot find.
func Complete(files []*File, read func(path string) ([]byte, error)) []*File {
	if !slices.ContainsFunc(files, func(f *File) bool { return IsLibrary(f.Path) }) {
		src, err := examples.Files.ReadFile(Library)
		if err != nil {
			panic(err)
		}
		files = append([]*File{Parse(Library, string(src))}, files...)
	}
	for i := 0; i < len(files); i++ {
		for _, n := range files[i].Outside {
			module, _ := split(n)
			path := filepath.Join(filepath.Dir(n.File), module+".tensy")
			if IsLibrary(path) || slices.ContainsFunc(files, func(f *File) bool { return filepath.Clean(f.Path) == path }) {
				continue
			}
			if src, err := read(path); err == nil {
				f := Parse(path, string(src))
				f.Extra = true
				files = append(files, f)
			}
		}
	}
	return files
}

// split takes muon.adam apart. Other names have no file.
func split(n Name) (file, id string) {
	if at := strings.LastIndex(n.ID, "."); at >= 0 {
		return n.ID[:at], n.ID[at+1:]
	}
	return "", n.ID
}

// Homes tells which function or type a name means.
type Homes struct {
	files []*File
	in    map[string][]*File // the files that define each name
}

func FindHomes(files []*File) Homes {
	h := Homes{files, map[string][]*File{}}
	for _, f := range files {
		for _, r := range f.Records {
			h.in[r.ID] = append(h.in[r.ID], f)
		}
		for _, fn := range f.Funcs {
			h.in[fn.ID] = append(h.in[fn.ID], f)
		}
	}
	return h
}

// Home finds the file that defines what a name means, or nil. Without a file in front, it is
// a name of the same file or of the standard library.
func (h Homes) Home(n Name) *File {
	module, id := split(n)
	in := h.in[id]
	if module != "" {
		if f := h.File(n.File, module); slices.Contains(in, f) {
			return f
		}
		return nil
	}
	if i := slices.IndexFunc(in, func(f *File) bool { return f.Path == n.File }); i >= 0 {
		return in[i]
	}
	if i := slices.IndexFunc(in, func(f *File) bool { return IsLibrary(f.Path) }); i >= 0 {
		return in[i]
	}
	return nil
}

// File finds the file that a name in front of a dot means: one in the same folder, or the standard library.
func (h Homes) File(from, module string) *File {
	i := slices.IndexFunc(h.files, func(f *File) bool {
		return Module(f.Path) == module && (IsLibrary(f.Path) || filepath.Dir(f.Path) == filepath.Dir(from))
	})
	if i < 0 {
		return nil
	}
	return h.files[i]
}

// Record finds the type of a parameter or field. It is nil for a plain tensor.
func (h Homes) Record(t *Type) *Record {
	if t == nil {
		return nil
	}
	name := Name{Pos: t.Pos, ID: t.Elem}
	if f := h.Home(name); f != nil {
		_, id := split(name)
		for _, r := range f.Records {
			if r.ID == id {
				return r
			}
		}
	}
	return nil
}

// Key tells the function or type that a name means from all others. It is "" for an unknown name.
func (h Homes) Key(n Name) string {
	_, id := split(n)
	switch f := h.Home(n); {
	case f == nil:
		return ""
	case len(h.in[id]) < 2 && id != "main":
		return id
	default:
		return f.Path + " " + id
	}
}

// Hint explains why a name is unknown. A value that could be a file has nothing after its dot.
func (h Homes) Hint(n Name) string {
	module, id := split(n)
	switch found := h.File(n.File, module); {
	case module == "":
		return h.suggest(id)
	case id == "" && found != nil:
		return ". Other files can only use the functions and types of " + module + ".tensy"
	case id != "" && found == nil:
		return ". There is no file " + module + ".tensy next to this one"
	}
	return ""
}

// suggest lists the files that define a name.
func (h Homes) suggest(id string) string {
	var all []string
	for _, f := range h.in[id] {
		all = append(all, Module(f.Path)+"."+id)
	}
	if len(all) == 0 {
		return ""
	}
	return ". Did you mean " + strings.Join(all, " or ") + "?"
}

// PathHint corrects a path that matches nothing because it names a file, as in f/muon.adam.
func (h Homes) PathHint(path string) string {
	steps, wrong := strings.Split(path, "/"), false
	for i, step := range steps {
		module, id := split(Name{ID: step})
		name, _, _ := strings.Cut(id, "[")
		if slices.ContainsFunc(h.in[name], func(f *File) bool { return Module(f.Path) == module }) {
			steps[i], wrong = id, true
		}
	}
	if !wrong {
		return ""
	}
	return ". Paths leave out the file, as in " + strings.Join(steps, "/")
}

// In is what a file calls a function or type that is defined at n.
func (n Name) In(file string) string {
	if n.File == file || IsLibrary(n.File) {
		return n.ID
	}
	return Module(n.File) + "." + n.ID
}

// Find returns the function that a command names. As in a program, one of another file needs its file in
// front, as in muon.adam, and the standard library comes after the files that the command was given.
func Find(files []*File, name string) (*Func, error) {
	module, id := split(Name{ID: name})
	var own, library []*Func
	for _, f := range files {
		for _, fn := range f.Funcs {
			switch {
			case fn.ID != id:
			case module == Module(f.Path), module == "" && !f.Extra && !IsLibrary(f.Path):
				own = append(own, fn)
			case module == "" && IsLibrary(f.Path):
				library = append(library, fn)
			}
		}
	}
	if len(own) == 0 {
		own = library
	}
	switch len(own) {
	case 0:
		return nil, fmt.Errorf("there is no function '%s'%s", name, FindHomes(files).suggest(id))
	case 1:
		return own[0], nil
	}
	var all []string
	for _, fn := range own {
		all = append(all, fmt.Sprintf("%s.%s at %s", Module(fn.File), id, fn.Pos))
	}
	return nil, fmt.Errorf("'%s' could be %s", name, strings.Join(all, " or "))
}
