val data = List(10, 20, 30, 40, 50)
val rdd = sc.parallelize(data)
rdd.collect()




val mappedRDD = rdd.map(x => x * 2)
mappedRDD.collect()

val filteredRDD = rdd.filter(x => x > 25)
filteredRDD.collect()



rdd.count()
rdd.reduce((a, b) => a + b)


val text = sc.parallelize(List("hello spark", "hello world"))
val words = text.flatMap(line => line.split(" "))
val pairs = words.map(word => (word, 1))
val counts = pairs.reduceByKey((a, b) => a + b)
counts.collect()
