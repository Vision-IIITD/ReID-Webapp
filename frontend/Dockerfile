FROM node:18.20.6-slim

WORKDIR /app

# Lockfile install: exact versions from package-lock.json, no resolution.
COPY package.json package-lock.json ./
RUN npm ci

COPY . .

# CRA dev server. HOST, PORT, WDS_SOCKET_PORT and REACT_APP_API_BASE_URL come from
# docker-compose.yml (environment + env_file); REACT_APP_* are read when the server starts.
EXPOSE 3000
CMD ["npm", "start"]
