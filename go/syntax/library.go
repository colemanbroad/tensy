package syntax

import (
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
				files = append(files, Parse(path, string(src)))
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

// near finds the file that a name in `from` means. One in the same folder comes first.
func near(files []*File, from, module string) (found *File) {
	for _, f := range files {
		if Module(f.Path) == module && (found == nil || filepath.Dir(f.Path) == filepath.Dir(from)) {
			found = f
		}
	}
	return found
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
		if f := near(h.files, n.File, module); slices.Contains(in, f) {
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

// File finds the file that a name in front of a dot means.
func (h Homes) File(from, module string) *File { return near(h.files, from, module) }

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

// Hint explains why a name is unknown.
func (h Homes) Hint(n Name) string {
	module, id := split(n)
	if module != "" && near(h.files, n.File, module) == nil {
		return ". There is no file " + module + ".tensy next to this one"
	} else if module != "" {
		return ""
	}
	var all []string
	for _, f := range h.in[id] {
		all = append(all, Module(f.Path)+"."+id)
	}
	if len(all) == 0 {
		return ""
	}
	return ". Did you mean " + strings.Join(all, " or ") + "?"
}

// In is what a file calls a function or type that is defined at n.
func (n Name) In(file string) string {
	if n.File == file || IsLibrary(n.File) {
		return n.ID
	}
	return Module(n.File) + "." + n.ID
}

// Find returns the function that a command names, as in adam or muon.adam. The standard library comes last.
func Find(files []*File, name string) (found *Func) {
	module, id := split(Name{ID: name})
	for _, f := range files {
		for _, fn := range f.Funcs {
			if fn.ID == id && (module == "" || module == Module(f.Path)) && (found == nil || IsLibrary(found.File)) {
				found = fn
			}
		}
	}
	return found
}
