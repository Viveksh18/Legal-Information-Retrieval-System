const path = require("path");
require("dotenv").config({ path: path.join(__dirname, ".env") });

const connectMongo = require("./db");
const express = require("express");
const cors = require("cors");

connectMongo();

const app = express();
const port = 5000;

app.use(cors());
app.use(express.json());

// Routes
app.use("/api/auth", require("./routes/auth"));

// Default route
app.get("/", (req, res) => {
  res.send("API Running...");
});

app.listen(port, () => {
  console.log(`Server running on http://localhost:${port}`);
});