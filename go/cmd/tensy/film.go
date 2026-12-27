package main

import (
	"fmt"
	"os"
	"os/signal"
	"strings"
	"time"
)

// play shows n pictures in five seconds, each in the place of the last one, which stays.
// It skips some if there are more than 30 per second. Ctrl-C jumps to the end.
func play(n int64, picture func(i int64) string) {
	const length, pause = 5 * time.Second, time.Second / 30
	stop := make(chan os.Signal, 1)
	signal.Notify(stop, os.Interrupt)
	defer signal.Stop(stop)
	fmt.Print("\x1b[?25l") // hide the cursor
	defer fmt.Print("\x1b[?25h")
	start, back := time.Now(), ""
	for i := int64(0); ; {
		shown := time.Now()
		text := strings.Replace(picture(i), "\n", "\x1b[K\n", 1) // the position can get shorter
		fmt.Print("\x1b[?2026h" + back + text + "\x1b[?2026l")   // all at once, in terminals that can
		if i == n-1 {
			return
		}
		back = fmt.Sprintf("\x1b[%dF", strings.Count(text, "\n"))
		due := start.Add(length * time.Duration(i+1) / time.Duration(n))
		select {
		case <-stop:
			i = n - 1
		case <-time.After(max(time.Until(due), time.Until(shown.Add(pause)))):
			i = min(n-1, max(i+1, int64(time.Since(start)*time.Duration(n)/length)))
		}
	}
}
