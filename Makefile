CC      := gcc
CFLAGS  := -Os -s -Wall -Wextra
TARGET  := polystrata-tui
SRC     := src/polystrata-tui.c
PREFIX  := $(HOME)/.local/bin

.PHONY: all install check clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $@ $<

install: $(TARGET)
	mkdir -p $(PREFIX)
	ln -sf $(CURDIR)/$(TARGET) $(PREFIX)/$(TARGET)

check: $(TARGET)
	bash -n ./run-qwen4-polystrata-server.sh
	DRY_RUN=1 ./run-qwen4-polystrata-server.sh sweet 64k medium >/dev/null
	DRY_RUN=1 ./run-qwen4-polystrata-server.sh q3fast 64k medium >/dev/null
	./$(TARGET) --print-default
	./$(TARGET) --list-models

clean:
	rm -f $(TARGET)
