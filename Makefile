bin/server: bin/Server.o \
            bin/Main.o \
            bin/Model.o \
            bin/MemoryBlock.o \
            bin/Request.o \
            bin/GenerativeRequest.o \
            bin/EmbeddingRequest.o \
            bin/GPU.o
	g++ -o bin/server bin/Server.o \
	    bin/Main.o \
	    bin/Model.o \
	    bin/MemoryBlock.o \
	    bin/Request.o \
	    bin/GenerativeRequest.o \
	    bin/EmbeddingRequest.o \
	    bin/GPU.o

bin/GPU.o: src/GPU.cpp
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/GPU.cpp -o bin/GPU.o

bin/Request.o: src/Request.cpp
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/Request.cpp -o bin/Request.o

bin/GenerativeRequest.o: src/GenerativeRequest.cpp
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/GenerativeRequest.cpp -o bin/GenerativeRequest.o

bin/EmbeddingRequest.o: src/EmbeddingRequest.cpp
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/EmbeddingRequest.cpp -o bin/EmbeddingRequest.o

bin/MemoryBlock.o: src/MemoryBlock.cpp
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/MemoryBlock.cpp -o bin/MemoryBlock.o

bin/Server.o: src/Server.cpp
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/Server.cpp -o bin/Server.o

bin/Model.o: src/Model.cpp
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/Model.cpp -o bin/Model.o

bin/Main.o: src/Main.cpp
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/Main.cpp -o bin/Main.o

.PHONY: clean
clean:
	rm -rf bin/*