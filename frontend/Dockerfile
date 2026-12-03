FROM node:22-bookworm-slim AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --ignore-scripts
COPY . .
RUN npm run build

FROM nginx/nginx-unprivileged:alpine@sha256:2f67b750ab262c5821e067286dd0dc1adaee0ee8418fbe4956e751ac614b668a
COPY --from=build /app/dist /usr/share/nginx/html
USER 101:101
EXPOSE 8080
