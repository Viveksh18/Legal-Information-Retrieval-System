const connectMongo = require('./db');
const express = require('express');
const cors = require("cors");

connectMongo();

const app = express();
const port = 5000;

app.use(cors()); 
app.use(express.json());

// Available routes
app.use('/api/auth',require('./routes/auth'))


app.listen(port, () => {
  console.log(`Server running on port http://localhost:${port}`);
});