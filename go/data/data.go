// Package data reads tensors from arguments and files, and writes and prints them.
package data

import (
	"archive/zip"
	"bufio"
	"bytes"
	"encoding/binary"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// Array holds numbers in row-major order. Conditions are 0 and 1.
type Array struct {
	Dims  []int64
	Data  []float64
	DType string // f32, f64, i64 or i1
}

// Read understands numbers such as 0.1 or [[1, 2], [3, 4]] and the names of .csv, .npy and .npz files.
// Only an .npz file holds several arrays. A single array has the name "".
func Read(text string) (map[string]Array, error) {
	ext := filepath.Ext(text)
	if !slices.Contains([]string{".csv", ".npy", ".npz"}, ext) {
		a, err := literal(text)
		return map[string]Array{"": a}, err
	}
	src, err := os.ReadFile(text)
	if err != nil {
		return nil, err
	}
	if ext == ".npz" {
		return unzip(text, src)
	}
	read := map[string]func([]byte) (Array, error){".csv": table, ".npy": npy}[ext]
	a, err := read(src)
	if err != nil {
		err = fmt.Errorf("%s: %w", text, err)
	}
	return map[string]Array{"": a}, err
}

// literal reads nested lists of numbers or conditions.
func literal(text string) (a Array, err error) {
	var v any
	if json.Unmarshal([]byte(text), &v) != nil {
		return a, fmt.Errorf("cannot read %q. Give a .csv, .npy or .npz file, or numbers such as 0.1 or [[1, 2], [3, 4]]", text)
	}
	for x := v; ; {
		list, ok := x.([]any)
		if !ok {
			break
		}
		a.Dims = append(a.Dims, int64(len(list)))
		if len(list) == 0 {
			break
		}
		x = list[0]
	}
	var walk func(x any, dims []int64) bool
	walk = func(x any, dims []int64) bool {
		switch x := x.(type) {
		case []any:
			return len(dims) > 0 && int64(len(x)) == dims[0] && !slices.ContainsFunc(x, func(y any) bool { return !walk(y, dims[1:]) })
		case float64:
			a.Data = append(a.Data, x)
		case bool:
			n := 0.0
			if x {
				n = 1
			}
			a.Data = append(a.Data, n)
		default:
			return false
		}
		return len(dims) == 0
	}
	if !walk(v, a.Dims) {
		return a, fmt.Errorf("the lists in %s need equal lengths and only numbers, true and false", text)
	}
	return a, nil
}

// table reads a CSV file into rows and columns. It skips a header, and a single column is a vector.
func table(src []byte) (a Array, err error) {
	r := csv.NewReader(bytes.NewReader(src))
	r.TrimLeadingSpace = true
	rows, err := r.ReadAll()
	if err != nil {
		return a, err
	}
	for i, row := range rows {
		for _, cell := range row {
			x, err := strconv.ParseFloat(strings.TrimSpace(cell), 64)
			if err != nil && i == 0 {
				rows, a.Data = rows[1:], nil
				break
			} else if err != nil {
				return a, fmt.Errorf("line %d has %q, which is not a number", i+1, cell)
			}
			a.Data = append(a.Data, x)
		}
	}
	if len(rows) == 0 {
		return a, errors.New("there are no numbers")
	}
	if a.Dims = []int64{int64(len(rows))}; len(rows[0]) > 1 {
		a.Dims = append(a.Dims, int64(len(rows[0])))
	}
	return a, nil
}

// ---- NumPy files ----

var header = regexp.MustCompile(`'descr': '([^']*)', 'fortran_order': (\w+), 'shape': \(([\d, ]*)\)`)

func decode[T int8 | uint8 | int16 | uint16 | int32 | uint32 | int64 | uint64 | float32 | float64](r io.Reader, n int64) ([]float64, error) {
	xs, out := make([]T, n), make([]float64, n)
	err := binary.Read(r, binary.LittleEndian, xs)
	for i, x := range xs {
		out[i] = float64(x)
	}
	return out, err
}

var decoders = map[string]func(io.Reader, int64) ([]float64, error){
	"|b1": decode[uint8], "|u1": decode[uint8], "|i1": decode[int8], "<u2": decode[uint16], "<i2": decode[int16],
	"<u4": decode[uint32], "<i4": decode[int32], "<u8": decode[uint64], "<i8": decode[int64], "<f4": decode[float32], "<f8": decode[float64],
}

func npy(src []byte) (a Array, err error) {
	if len(src) < 12 || string(src[:6]) != "\x93NUMPY" {
		return a, errors.New("this is not a NumPy file")
	}
	start, size := 10, int(binary.LittleEndian.Uint16(src[8:]))
	if src[6] > 1 {
		start, size = 12, int(binary.LittleEndian.Uint32(src[8:]))
	}
	if start+size > len(src) {
		return a, errors.New("the file is cut off")
	}
	m := header.FindSubmatch(src[start : start+size])
	if m == nil || decoders[string(m[1])] == nil {
		return a, fmt.Errorf("cannot read arrays of this kind: %s", bytes.TrimSpace(src[start:start+size]))
	}
	n := int64(1)
	for _, d := range strings.FieldsFunc(string(m[3]), func(r rune) bool { return r == ',' || r == ' ' }) {
		size, err := strconv.ParseInt(d, 10, 64)
		if err != nil {
			return a, err
		}
		a.Dims, n = append(a.Dims, size), n*size
	}
	if string(m[2]) == "True" && len(a.Dims) > 1 {
		return a, errors.New("the array is stored by columns. Save numpy.ascontiguousarray(x) instead")
	}
	if n > int64(len(src)) {
		return a, errors.New("the file is cut off")
	}
	a.Data, err = decoders[string(m[1])](bytes.NewReader(src[start+size:]), n)
	return a, err
}

func unzip(path string, src []byte) (map[string]Array, error) {
	z, err := zip.NewReader(bytes.NewReader(src), int64(len(src)))
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	out := map[string]Array{}
	for _, f := range z.File {
		r, err := f.Open()
		if err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		body, err := io.ReadAll(r)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		name := strings.TrimSuffix(f.Name, ".npy")
		if out[name], err = npy(body); err != nil {
			return nil, fmt.Errorf("%s in %s: %w", name, path, err)
		}
	}
	return out, nil
}

// Write saves arrays to an .npz file, which numpy.load reads.
func Write(path string, names []string, arrays []Array) error {
	file, err := os.Create(path)
	if err != nil {
		return err
	}
	defer file.Close()
	z := zip.NewWriter(file)
	for i, a := range arrays {
		w, err := z.Create(names[i] + ".npy")
		if err != nil {
			return err
		}
		if err := a.npy(w); err != nil {
			return err
		}
	}
	if err := z.Close(); err != nil {
		return err
	}
	return file.Close()
}

func (a Array) npy(w io.Writer) error {
	kind := map[string]string{"f32": "<f4", "f64": "<f8", "i64": "<i8", "i1": "|b1"}[a.DType]
	shape := ""
	for _, d := range a.Dims {
		shape += fmt.Sprintf("%d, ", d)
	}
	head := fmt.Sprintf("{'descr': '%s', 'fortran_order': False, 'shape': (%s), }", kind, strings.TrimSuffix(shape, " "))
	head += strings.Repeat(" ", 63-(10+len(head))%64) + "\n"
	out := bufio.NewWriter(w)
	fmt.Fprintf(out, "\x93NUMPY\x01\x00%c%c%s", len(head)%256, len(head)/256, head)
	var err error
	switch a.DType {
	case "f32":
		err = encode(out, a.Data, func(x float64) float32 { return float32(x) })
	case "f64":
		err = encode(out, a.Data, func(x float64) float64 { return x })
	case "i64":
		err = encode(out, a.Data, func(x float64) int64 { return int64(x) })
	case "i1":
		err = encode(out, a.Data, func(x float64) bool { return x != 0 })
	}
	return errors.Join(err, out.Flush())
}

func encode[T any](w io.Writer, xs []float64, to func(float64) T) error {
	out := make([]T, len(xs))
	for i, x := range xs {
		out[i] = to(x)
	}
	return binary.Write(w, binary.LittleEndian, out)
}

// ---- printing ----

// ends lists the positions to print, with -1 for a gap in the middle.
func ends(n, most int64) (out []int64) {
	for i := range n {
		if n <= most || i < most/2 || i >= n-most/2 {
			out = append(out, i)
		} else if i == most/2 {
			out = append(out, -1)
		}
	}
	return out
}

// String writes one matrix per position of the axes before the last two, or a list below its curve.
func (a Array) String(axes []string, screen Screen) string {
	screen.Height = 0
	n, _, page := a.pages(axes, screen)
	var out strings.Builder
	for _, i := range ends(n, 10) {
		if i < 0 {
			out.WriteString("…\n")
		} else {
			out.WriteString(page(i))
		}
	}
	return strings.TrimSuffix(out.String(), "\n")
}

// Film gives n pictures that each fit on the screen, for showing them one after the other.
// n is 0 if there are no pictures, if ten are enough to print them all or if the screen cannot change.
func (a Array) Film(axes []string, screen Screen) (n int64, picture func(i int64) string) {
	n, drawn, picture := a.pages(axes, screen)
	if !drawn || n <= 10 || screen.Height == 0 {
		n = 0
	}
	return n, picture
}

// pages splits an array into n matrices along the axes before the last two, and writes any of them.
// Where both have at least 16 entries, conditions are drawn, and with colors so are numbers.
// A last axis rgb of length 3 is then red, green and blue. Otherwise a long axis shows its ends.
func (a Array) pages(axes []string, screen Screen) (n int64, drawn bool, page func(i int64) string) {
	most, gap := int64(10), "  "
	condition := a.DType == "i1"
	if condition && len(a.Dims) > 0 {
		most, gap = 120, ""
	}
	cell := func(x float64) string {
		switch {
		case gap == "":
			return map[bool]string{false: "·", true: "█"}[x != 0]
		case condition:
			return strconv.FormatBool(x != 0)
		case a.DType == "i64":
			return strconv.FormatInt(int64(x), 10)
		}
		return strconv.FormatFloat(x, 'g', 5, 64)
	}
	parts, inner := int64(1), a.Dims
	if n := len(inner); colored(axes, inner) && inner[n-2] >= 16 && inner[n-3] >= 16 && screen.Colors > 0 && !condition {
		parts, inner = 3, inner[:n-1]
	}
	dims := slices.Concat([]int64{1, 1}, inner)
	rows, cols, outer := dims[len(dims)-2], dims[len(dims)-1], inner[:max(0, len(inner)-2)]
	drawn = rows >= 16 && cols >= 16 && (condition || screen.Colors > 0)
	n = 1
	for _, d := range outer {
		n *= d
	}
	lo, hi := math.Inf(1), math.Inf(-1)
	for _, x := range a.Data {
		if finite(x) {
			lo, hi = min(lo, x), max(hi, x)
		}
	}
	lines := math.MaxInt32 / 4 // for a picture
	if screen.Height > 0 {
		lines = max(1, screen.Height-3) // below its position, and above its scale and the cursor
	}
	size := rows * cols * parts
	return n, drawn, func(i int64) string {
		var out strings.Builder
		if len(a.Dims) == 1 && cols > most && !condition && screen.Colors > 0 && lo < hi {
			out.WriteString(screen.curve(a.Data, even(len(a.Data)), lo, hi))
		}
		at, left := "", i
		for k, d := range slices.Backward(outer) {
			at, left = fmt.Sprintf(" %s=%d", axes[k], left%d)+at, left/d
		}
		if at != "" {
			fmt.Fprintf(&out, "[%s]\n", at[1:])
		}
		data := a.Data[i*size:]
		if drawn {
			switch p := (picture{rows, cols, parts, data}); {
			case condition:
				out.WriteString(p.fit(4*lines, 2*screen.Width).dots())
			case parts == 3:
				p = p.fit(2*lines, screen.Width)
				out.WriteString(p.blocks(screen, p.rgb))
			default:
				p = p.fit(2*lines, screen.Width)
				out.WriteString(p.blocks(screen, func(r, c int64) color { return heat(p.at(r, c, 0), lo, hi) }) + screen.scale(lo, hi))
			}
			return out.String()
		}
		across, width := ends(cols, most), map[int64]int{}
		var cells [][]string
		for _, r := range ends(rows, most) {
			var line []string
			for _, c := range across {
				text := "…"
				if r >= 0 && c >= 0 {
					text = cell(data[r*cols+c])
				}
				line, width[c] = append(line, text), max(width[c], len([]rune(text)))
			}
			if r < 0 {
				line = []string{"…"}
			}
			cells = append(cells, line)
		}
		for _, line := range cells {
			for i, text := range line {
				if len(line) == len(across) {
					text = fmt.Sprintf("%*s", width[across[i]], text)
				}
				line[i] = text
			}
			out.WriteString(strings.Join(line, gap) + "\n")
		}
		return out.String()
	}
}
