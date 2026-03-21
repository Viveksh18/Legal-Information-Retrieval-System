const mongoose = require('mongoose');

const mongoURL = 'mongodb://localhost:27017/Agenticmodel';

const connectMongo = async () => {
  try {
    await mongoose.connect(mongoURL);
    console.log("Connect Successful");
  } catch (error) {
    console.log("Connection Failed:", error);
  }
};

module.exports = connectMongo;

