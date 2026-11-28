# Every object also depends on the headers, so that changing a .h file rebuilds the objects.
HEADERS = $(wildcard include/*.h)

bin/server: bin/Server.o \
            bin/Main.o \
            bin/Model.o \
            bin/MemoryBlock.o \
            bin/Request.o \
            bin/GenerativeRequest.o \
            bin/EmbeddingRequest.o \
            bin/GPU.o \
            bin/SchedulingPolicy.o \
            bin/ServerPrinter.o
	g++ -o bin/server bin/Server.o \
	    bin/Main.o \
	    bin/Model.o \
	    bin/MemoryBlock.o \
	    bin/Request.o \
	    bin/GenerativeRequest.o \
	    bin/EmbeddingRequest.o \
	    bin/GPU.o \
	    bin/SchedulingPolicy.o \
	    bin/ServerPrinter.o

bin/SchedulingPolicy.o: src/SchedulingPolicy.cpp $(HEADERS)
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/SchedulingPolicy.cpp -o bin/SchedulingPolicy.o

bin/GPU.o: src/GPU.cpp $(HEADERS)
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/GPU.cpp -o bin/GPU.o

bin/Request.o: src/Request.cpp $(HEADERS)
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/Request.cpp -o bin/Request.o

bin/GenerativeRequest.o: src/GenerativeRequest.cpp $(HEADERS)
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/GenerativeRequest.cpp -o bin/GenerativeRequest.o

bin/EmbeddingRequest.o: src/EmbeddingRequest.cpp $(HEADERS)
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/EmbeddingRequest.cpp -o bin/EmbeddingRequest.o

bin/MemoryBlock.o: src/MemoryBlock.cpp $(HEADERS)
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/MemoryBlock.cpp -o bin/MemoryBlock.o

bin/Server.o: src/Server.cpp $(HEADERS)
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/Server.cpp -o bin/Server.o

bin/ServerPrinter.o: src/ServerPrinter.cpp $(HEADERS)
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/ServerPrinter.cpp -o bin/ServerPrinter.o

bin/Model.o: src/Model.cpp $(HEADERS)
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/Model.cpp -o bin/Model.o

bin/Main.o: src/Main.cpp $(HEADERS)
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/Main.cpp -o bin/Main.o

.PHONY: clean
clean:
	rm -rf bin/*
